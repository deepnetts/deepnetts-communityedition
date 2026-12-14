package deepnetts.net.loss;


import deepnetts.net.NeuralNetwork;
import javax.visrec.ml.data.DataSet;
import deepnetts.data.MLDataItem;
import deepnetts.tensor.Tensor;
import deepnetts.tensor.TensorBase;

/**
 * A loss function: computes the output errors for each sample, and adds
 * up the total loss over many samples.
 *
 * <p>A typical epoch calls {@link #reset()}, then
 * {@link #addPatternError(TensorBase, TensorBase)} once per sample or
 * batch, then {@link #getTotal()}. {@link #valueFor(NeuralNetwork, DataSet)}
 * does all three for a whole data set.
 *
 * @see LossType
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#loss-function">Glossary: loss function</a>
 * @since 4.0.0
 */
public interface LossFunction {

    //public float[] addPatternError(float[] predictedOutput, float[] targetOutput);
    
    /**
     * Computes the output errors for one sample or one batch, and adds its
     * loss to the total.
     * 
     * @param predictedOutput the network's output: a {@code Tensor1D} for one
     *        sample, or a {@code Tensor2D} with one column per sample
     * @param targetOutput the correct output, with the same shape
     * @return the output errors, {@code predicted - target}. The tensor belongs
     *         to this loss function: the next call overwrites it.
     */
    public TensorBase addPatternError(TensorBase predictedOutput, TensorBase targetOutput);

    /**
     * Sets the regularization term that {@link #getTotal()} adds to the
     * loss. The trainer calls it once per epoch with {@code lambda} times the
     * network's L1 or L2 weight sum.
     * 
     * @param regSum the regularization term; it replaces the previous one
     */
    public void addRegularizationSum(float regSum);

    /**
     * Returns the average loss over all samples added since the last
     * {@link #reset()}.
     * 
     * @return the total loss, or {@code NaN} if no sample was added
     */
    public float getTotal();
    
    /**
     * Returns a loss value for the last sample added. Each implementation
     * defines it differently; see the implementing classes.
     * 
     * @return the loss value of the last sample
     */
    public float getPatternLoss();

    /**
     * Sets the total loss and the sample count to 0, and clears the
     * regularization term.
     */
    public void reset();

    /**
     * Computes the loss of a network on a data set: resets this loss
     * function, predicts every item, and returns {@link #getTotal()}.
     * 
     * @param nnet the network to evaluate
     * @param dataSet the items to predict; for a network built for batches,
     *        each item must hold a whole batch
     * @return the total loss on the data set
     */
    default public float valueFor(NeuralNetwork nnet, DataSet<? extends MLDataItem> dataSet) {
        reset();

        for(MLDataItem dsItem : dataSet) {
            nnet.setInput(dsItem.getInput());
            TensorBase output = nnet.getOutputAsTensor();
            addPatternError(output, dsItem.getTargetOutput());
        }
        return getTotal();
    }

}
