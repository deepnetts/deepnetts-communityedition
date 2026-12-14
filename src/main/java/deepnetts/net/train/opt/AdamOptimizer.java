package deepnetts.net.train.opt;

import deepnetts.net.layers.AbstractLayer;
import deepnetts.net.train.TrainingEvent;
import deepnetts.net.train.TrainingListener;
import deepnetts.util.DeepNettsException;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.Tensor4D;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;


// on ga prakticno centrira/normalizuje/standardizuje, oduzima mean i deli sa std!
/**
 * Adam: combines momentum with RMSprop. For each weight it keeps a moving
 * average of the gradients, {@code m}, and of the squared gradients,
 * {@code v}:
 * <pre>
 *   m = 0.9 * m + 0.1 * gradient
 *   v = 0.999 * v + 0.001 * gradient^2
 *   change = -learningRate * m' / (sqrt(v') + 1e-8)
 * </pre>
 * where {@code m'} and {@code v'} are {@code m} and {@code v} divided by
 * {@code 1 - 0.9^t} and {@code 1 - 0.999^t}. This "bias correction"
 * makes up for {@code m} and {@code v} starting at 0. With these
 * defaults, a learning rate of 0.001 is typical.
 *
 * <p>The trainer registers this optimizer as a {@link TrainingListener},
 * so it can update the bias correction.
 *
 * @implNote Differences from the paper:
 * <ul>
 *   <li>{@code t} is the epoch number, not the step number, so within an
 *       epoch the bias correction stays the same. With a constant
 *       gradient, the first epoch's steps drift from 1 to about 2 and
 *       then to 0.4 times the learning rate.
 *   <li>Gradients are limited to the range -0.9 to 0.9.
 *   <li>In batch mode each sample of a batch counts as a separate step,
 *       so the change of a batch grows with the batch size.
 *   <li>{@code v} starts as a copy of the layer's current weight changes,
 *       not as 0. After a first training, some are negative, so training
 *       the same network again makes the weights {@code NaN}.
 * </ul>
 * @see <a href="https://arxiv.org/abs/1412.6980">Kingma and Ba, Adam: A
 *      Method for Stochastic Optimization</a>
 * @since 4.0.0
 */
public final class AdamOptimizer implements Serializable, Optimizer, TrainingListener {
   /*
    https://machinelearningmastery.com/adam-optimization-from-scratch/
 * za learning rate koristiti 0.001f i ond akonvergira inace baca NaN odmah
 * 
 * Adaptive Moment Estimation (Adam) [14] is another method that computes adaptive learning rates for each parameter. 
 * In addition to storing an exponentially decaying average of past squared gradients vt like Adadelta and RMSprop,
 * Adam also keeps an exponentially decaying average of past gradients mt, similar to momentum.
 * 
 *  adam pored sume kvdrata gradijenata cuva i sumu gradijeneata
    
    izbaci bias correction faktor  i prvu iteraciju uradi sa standardnim sgd

    */
    
    private static final long serialVersionUID = 6890113339772540541L;    
    
    /**
     * The global learning rate.
     *
     * @serial
     */
    private float learningRate; // global learning rate 
    
    // moving average sum of sqared gradients
    /**
     * {@code v}: the moving average of the squared gradients of each weight.
     *
     * @serial
     */
    private final TensorBase movAvgGradSqrSum;  
    /**
     * {@code movAvgGradSqrSum} as a {@code Tensor2D}, or {@code null}.
     *
     * @serial
     */
    private Tensor2D movAvgGradSqrSum2D;  
    /**
     * {@code movAvgGradSqrSum} as a {@code Tensor4D}, or {@code null}.
     *
     * @serial
     */
    private Tensor4D movAvgGradSqrSum4D;  
    /**
     * {@code v} for each bias.
     *
     * @serial
     */
    private final Tensor1D movAvgBiasGradSqrSum;
    
    // moving average of sradient sum
    /**
     * {@code m}: the moving average of the gradients of each weight.
     *
     * @serial
     */
    private final  TensorBase movAvgGradSum;  // add prev grad sum not only sqr sum
    /**
     * {@code movAvgGradSum} as a {@code Tensor2D}, or {@code null}.
     *
     * @serial
     */
    private  Tensor2D movAvgGradSum2D;
    /**
     * {@code movAvgGradSum} as a {@code Tensor4D}, or {@code null}.
     *
     * @serial
     */
    private  Tensor4D movAvgGradSum4D;
    /**
     * {@code m} for each bias.
     *
     * @serial
     */
    private final  Tensor1D movAvgBiasGradSum;
    
    /**
     * The decay rate of {@code m}, 0.9.
     *
     * @serial
     */
    private final float beta1=0.9f;
    /**
     * The decay rate of {@code v}, 0.999.
     *
     * @serial
     */
    private final float beta2=0.999f;
    
    // bias correction factor for mov avg in the beggining, since it is zero
    /**
     * {@code beta1} to the power of the epoch number.
     *
     * @serial
     */
    private float biasCorrection1=0.9f;        
    /**
     * {@code beta2} to the power of the epoch number.
     *
     * @serial
     */
    private float biasCorrection2=0.999f;  
    
    /**
     * A small number that prevents division by zero.
     *
     * @serial
     */
    private float eps = 1e-8f; // in original paper e-8 in keras e-7    
        
    
    /**
     * Creates this optimizer for the given layer, with the layer's current
     * learning rate.
     * 
     * @param layer the layer whose weights this optimizer changes; its
     *        weights must already exist
     */
    public AdamOptimizer(AbstractLayer layer) {
        this.learningRate = layer.getLearningRate();

        this.movAvgBiasGradSqrSum = new Tensor1D(layer.getDeltaBiases().numElements());                
        this.movAvgGradSqrSum = layer.getDeltaWeights().copy();   // mov avg of squared grad sum
        if(movAvgGradSqrSum instanceof Tensor2D) {
            movAvgGradSqrSum2D = (Tensor2D)movAvgGradSqrSum;
        } else if(movAvgGradSqrSum instanceof Tensor4D) {
            movAvgGradSqrSum4D = (Tensor4D)movAvgGradSqrSum;
        }   
        
        this.movAvgBiasGradSum = new Tensor1D(layer.getDeltaBiases().numElements());              
        this.movAvgGradSum = layer.getDeltaWeights().copy();   // mov avg of grad sum
        if(movAvgGradSum instanceof Tensor2D) {
            movAvgGradSum2D = (Tensor2D)movAvgGradSum;
        } else if(movAvgGradSqrSum instanceof Tensor4D) {
            movAvgGradSum4D = (Tensor4D)movAvgGradSum;
        }      
        
    }    
    
    // ave izracunaj kao u AdaDelta i dodaj deo za sumu gradijenata
    // dodaj i korkciju ibasa - procitaj detaljnije tu rkoreciju biasa i zasto
    // https://medium.com/@weidagang/demystifying-the-adam-optimizer-in-machine-learning-4401d162cb9e
    // https://stats.stackexchange.com/questions/232741/why-is-it-important-to-include-a-bias-correction-term-for-the-adam-optimizer-for
    // https://medium.com/@weidagang/demystifying-the-adam-optimizer-in-machine-learning-4401d162cb9e
    // https://www.geeksforgeeks.org/adam-optimizer/
     // https://ruder.io/optimizing-gradient-descent/index.html#adam
    /**
     * {@inheritDoc}
     * 
     * @throws DeepNettsException if {@code idxs} does not have 2 or 4
     *         indexes
     */
    @Override
    public float calculateDeltaWeight(float grad, final int... idxs) {
        if (Math.abs(grad) > 0.9f) grad = Math.signum(grad)*0.9f; // limit gradients
        if (idxs.length == 2) {
            
            // calculate moving average gradient sum
            final float movAvgGrSum = beta1 * movAvgGradSum2D.get(idxs[ROW_IDX], idxs[COL_IDX]) + (1-beta1) * grad;
            movAvgGradSum2D.set(movAvgGrSum, idxs[ROW_IDX], idxs[COL_IDX]);
            final float movAvgGrSumCorrected = movAvgGrSum / (1-biasCorrection1);
            
            // calculate moving average gradient sqr sum
            final float movAvgGrSqrSum = beta2 * movAvgGradSqrSum2D.get(idxs[ROW_IDX], idxs[COL_IDX]) + (1-beta2) * grad * grad;
            movAvgGradSqrSum2D.set(movAvgGrSqrSum, idxs[ROW_IDX], idxs[COL_IDX]);
            final float movAvgGrSqrSumCorrected = movAvgGrSqrSum / (1-biasCorrection2);
       
             // calculate weight change
            final float deltaWeight = -(learningRate * movAvgGrSumCorrected) / ((float)Math.sqrt(movAvgGrSqrSumCorrected)+eps);
           
            return deltaWeight;
        }  else if (idxs.length==4) {        
            
            // calculate moving average gradient sum
            final float movAvgGrSum = beta1 * movAvgGradSum4D.get(idxs[0], idxs[1], idxs[2], idxs[3]) + (1-beta1) * grad;
            movAvgGradSum4D.set(movAvgGrSum, idxs[0], idxs[1], idxs[2], idxs[3]);
            final float movAvgGrSumCorrected = movAvgGrSum / (1-biasCorrection1);

            // calculate moving average gradient sqr sum
            final float movAvgGrSqrSum = beta2 * movAvgGradSqrSum4D.get(idxs[0], idxs[1], idxs[2], idxs[3]) + (1-beta2) * grad * grad;
            movAvgGradSqrSum4D.set(movAvgGrSqrSum, idxs[0], idxs[1], idxs[2], idxs[3]);
            final float movAvgGrSqrSumCorrected = movAvgGrSqrSum / (1-biasCorrection2);

            // calculate weight change
            final float deltaWeight = -(learningRate * movAvgGrSumCorrected) / ((float)Math.sqrt(movAvgGrSqrSumCorrected)+eps);
            
            return deltaWeight;
        } else {
            throw new DeepNettsException("Bad tensor index!");
        }        
    }

    @Override
    public float calculateDeltaBias(float grad, int idx) {
        if (Math.abs(grad) > 0.9f) grad = Math.signum(grad)*0.9f; // limit gradients
        
         // calculate moving average bias gradient sum
        final float movAvgBiasGrSum = beta1 * movAvgBiasGradSum.get(idx) + (1-beta1) * grad;
        movAvgBiasGradSum.set(movAvgBiasGrSum, idx);  
        final float movAvgGrSumCorrected = movAvgBiasGrSum / (1-biasCorrection1);
        
        // calculate moving average gradient sqr sum
        final float movAvgSqrSum = beta2 * movAvgBiasGradSqrSum.get(idx) + (1-beta2) * grad * grad;
        movAvgBiasGradSqrSum.set(movAvgSqrSum, idx);         
        final float movAvgBiasGrSqrSumCorrected = movAvgSqrSum / (1-biasCorrection2);              
        
        final float deltaBias = -(float)(learningRate*movAvgGrSumCorrected) / ((float)Math.sqrt(movAvgBiasGrSqrSumCorrected)+eps);  
       
        return deltaBias;
    }
    
    /**
     * At the start of each epoch, advances the bias correction by one
     * step.
     * 
     * @param event the training event
     */
    @Override
    public void handleEvent(TrainingEvent event) {
        if (event.getType() == TrainingEvent.EPOCH_STARTED) {
            // TODO: akoporaste preko 1 korekcija ide u negativno
            biasCorrection1 = biasCorrection1 * beta1; 
            biasCorrection2 = biasCorrection2 * beta2;
        }
    }    
    
    @Override
    public void setLearningRate(float learningRate) {
        this.learningRate = learningRate;
    }    

    /**
     * Not supported.
     * 
     * @param grad ignored
     * @return never returns
     * @throws UnsupportedOperationException always
     */
    @Override
    public TensorBase calculateDeltaWeight(TensorBase grad) {
        throw new UnsupportedOperationException("Not supported yet."); // Generated from nbfs://nbhost/SystemFileSystem/Templates/Classes/Code/GeneratedMethodBody
    }

    /**
     * Not supported.
     * 
     * @param grad ignored
     * @return never returns
     * @throws UnsupportedOperationException always
     */
    @Override
    public Tensor1D calculateDeltaBias(Tensor1D grad) {
        throw new UnsupportedOperationException("Not supported yet."); // Generated from nbfs://nbhost/SystemFileSystem/Templates/Classes/Code/GeneratedMethodBody
    }
    
}
