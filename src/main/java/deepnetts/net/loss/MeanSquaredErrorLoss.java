package deepnetts.net.loss;

import deepnetts.net.NeuralNetwork;
import deepnetts.net.layers.Layer;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;

/**
 * Mean squared error, the loss for <a href="https://www.deepnetts.com/cookbook/glossary/#regression">regression</a>:
 * the average of the squared differences between the predicted and target
 * outputs.
 *
 * <p>The total loss is
 * <pre>
 *   E = sum((y - t)^2) / (2 * N * K) + regularization
 * </pre>
 * where the sum runs over all {@code N} samples and their {@code K}
 * outputs. The factor 2 makes the derivative simple: for one output it is
 * just {@code y - t}, the output error.
 *
 * <p>Use it with a {@code LINEAR} output layer, through
 * {@link LossType#MEAN_SQUARED_ERROR}.
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#mean-squared-error-mse">Glossary: mean squared
 *      error</a>
 * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#regression">Developer guide: regression</a>
 * @since 4.0.0
 */
public final class MeanSquaredErrorLoss implements LossFunction, Serializable {
    
    private static final long serialVersionUID  = 6004545721099801809L;
    
    /**
     * The output errors returned by {@link #addPatternError}.
     *
     * @serial
     */
    private TensorBase outputErrorTsr; // moze biti 1D ili 2D
    /**
     * The sum of the squared errors since the last reset.
     *
     * @serial
     */
    private float totalError = 0;
    /**
     * The number of samples added since the last reset.
     *
     * @serial
     */
    private int patternCount = 0;
    /**
     * The regularization term added by {@link #getTotal()}.
     *
     * @serial
     */
    private float regularizationSum = 0;
    /**
     * The sum of the squared errors of the last single sample.
     *
     * @serial
     */
    private float patternLoss=0;
    /**
     * Not used.
     *
     * @serial
     */
    private TensorBase patternLossTsr; 
    /**
     * The batch size of the network, or 1.
     *
     * @serial
     */
    private int batchSize = 1;
    /**
     * The last batch of predictions. Not used after it is set.
     *
     * @serial
     */
    private Tensor2D predictedOut2D;
    
    /**
     * Creates a mean squared error loss sized for the given network's
     * outputs and batch size.
     * 
     * @param neuralNet the network; its input and output layers must already
     *        exist
     */
    public MeanSquaredErrorLoss(NeuralNetwork neuralNet) {
       // outputError = new float[neuralNet.getOutputLayer().getWidth()];
       boolean isBatch = neuralNet.getInputLayer().getBatchSize()> 1;
        TensorBase networkOutput = neuralNet.getOutputLayer().getOutputs(); // zasto je ovaj null jer jo snije zavrsio kreiranje mreze
        if  (!isBatch) { //(networkOutput instanceof Tensor1D) {
            int width = neuralNet.getOutputLayer().getWidth();
            outputErrorTsr = new Tensor1D(width);
        } else { // if (networkOutput instanceof Tensor2D) {            
            int outWidth = neuralNet.getOutputLayer().getWidth();
            batchSize = neuralNet.getInputLayer().getBatchSize();
            patternLossTsr = new Tensor2D(outWidth, batchSize);
            outputErrorTsr = new Tensor2D(outWidth, batchSize);
        }        
    }
     

    /**
     * Adds output error vector for the given predicted and target output vectors
     * to total error sum and returns and  error vector.
     *
     * @param predictedOutput   
     * @param targetOutput  
     * @return
     */
    /*
    @Override
    public float[] addPatternError(final float[] predictedOutput, final float[] targetOutput) {
        for (int i = 0; i < predictedOutput.length; i++) {
            outputError[i] = predictedOutput[i] - targetOutput[i];
            patternLoss = outputError[i] * outputError[i];
            totalError += patternLoss;
        }

        patternCount++;
        return outputError;
    }
    */
    
    /**
     * {@inheritDoc}
     * 
     * @implNote For a batch, {@link #getPatternLoss()} is not updated.
     */
    @Override
    public TensorBase addPatternError(TensorBase predictedOut, TensorBase targetOut) {
        // za 1d i 
        if (predictedOut instanceof Tensor1D) {
            predictedOut.sub(targetOut, outputErrorTsr);
            patternLoss = outputErrorTsr.sumSqr();
            totalError += patternLoss; 
            // same as code below
//            for (int i = 0; i < predictedOutput.length; i++) {
//                outputError[i] = predictedOutput[i] - targetOutput[i];
//                patternLoss = outputError[i] * outputError[i];
//                totalError += patternLoss;
//            }

            patternCount++;
        } else if (predictedOut instanceof Tensor2D) { // 2d/batch out
            predictedOut2D = (Tensor2D)predictedOut;
            predictedOut.sub(targetOut, outputErrorTsr);
            totalError += outputErrorTsr.sumSqr();
            patternCount += predictedOut2D.cols();
        }
        
        
        return outputErrorTsr;        
    }    

    /**
     * {@inheritDoc}
     */
    @Override
    public void addRegularizationSum(final float regSum) {
       regularizationSum = regSum;
    }    
    
    /**
     * Returns {@code sum((y - t)^2) / (2 * N * K)} plus the regularization
     * term.
     * 
     * @return the total loss, or {@code NaN} if no sample was added
     * @throws IllegalStateException if the output errors are neither a
     *         {@code Tensor1D} nor a {@code Tensor2D}
     */
    @Override
    public float getTotal() {
        // a sta ako je mini batch ond aje patternCount drugaciji - analiziraj loss u mini batch modu i online modu
        if (outputErrorTsr instanceof Tensor1D) {
            return ( totalError / (2 * patternCount * outputErrorTsr.numElements() ) ) + regularizationSum; // iz ng slajdova i regularizacija bi trebalo da se deli sa 1/2*patternCount
        } else if (outputErrorTsr instanceof Tensor2D) {
            return ( totalError / (2 * patternCount * ((Tensor2D)outputErrorTsr).rows() ) ) + regularizationSum;
        } else {
            throw new IllegalStateException("Illegal tensor dimensions");
        }
        // https://www.coursera.org/learn/deep-neural-network/lecture/qcogH/mini-batch-gradient-descent 9:08 DELI REGULARIZACIJU SA 1/2N
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void reset() {
        totalError = 0;
        patternCount = 0;
        regularizationSum = 0;
    }

    /**
     * Returns the sum of the squared errors of the last single sample, not
     * divided by anything.
     * 
     * @return the sum of squared errors, or the value from the last single
     *         sample in batch mode
     */
    @Override
    public float getPatternLoss() {
        return patternLoss;
    }



}
