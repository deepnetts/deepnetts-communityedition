package deepnetts.net.train.opt;

import deepnetts.net.layers.AbstractLayer;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.TensorBase;
import deepnetts.util.DeepNettsException;

/**
 * Computes how much each weight and bias changes in one training step,
 * from its gradient. Layers call it during the backward pass and add the
 * returned change to their weight changes.
 *
 * <p>Create optimizers with {@link #create(OptimizerType, AbstractLayer)};
 * the trainer does this for every layer when training starts.
 *
 * @see OptimizerType
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#optimizer">Glossary: optimizer</a>
 * @since 4.0.0
 */
public interface Optimizer {
//    public float EPS = 1e-6f;
    
    /**
     * Returns the change for one weight. Adaptive optimizers also update the
     * state they keep for that weight.
     * 
     * @param gradient the gradient of the loss with respect to the weight
     * @param index the position of the weight: {@code row, column} for a
     *        fully connected layer, or four indexes for a convolutional filter
     * @return the change to add to the weight
     */
    public float calculateDeltaWeight(final float gradient, final int... index);
   
    /**
     * Turns a whole tensor of gradients into weight changes, in place.
     * 
     * @param grad the gradients; replaced by the changes
     * @return {@code grad}
     * @throws UnsupportedOperationException in every optimizer except SGD and
     *         momentum
     */
    public TensorBase calculateDeltaWeight(final TensorBase grad);

    
    /**
     * Returns the change for one bias.
     * 
     * @param gradient the gradient of the loss with respect to the bias
     * @param idx the index of the bias
     * @return the change to add to the bias
     */
    public float calculateDeltaBias(final float gradient, final int idx);
    
    /**
     * Turns a vector of bias gradients into bias changes, in place.
     * 
     * @param grad the gradients; replaced by the changes
     * @return {@code grad}
     * @throws UnsupportedOperationException in every optimizer except SGD and
     *         momentum
     */
    public Tensor1D calculateDeltaBias(final Tensor1D grad);
    
    /**
     * Sets the learning rate used from now on. The trainer calls this method,
     * for example for learning rate decay.
     * 
     * @param learningRate the new learning rate
     */
    public void setLearningRate(float learningRate);
    
    /**
     * Creates an optimizer of the given type for the given layer. The
     * optimizer reads the layer's learning rate and momentum now, so set them
     * on the layer first.
     * 
     * @param type the type of optimizer
     * @param layer the layer whose weights it changes; its weights must
     *        already exist
     * @return a new optimizer
     */
    public static Optimizer create(OptimizerType type, AbstractLayer layer) {
        switch (type) {
            case SGD:
                return new SgdOptimizer(layer);
            case MOMENTUM:
                return new MomentumOptimizer(layer); // ovaj mora da zna jel je 2d ili 4d weights
            case ADAGRAD:
                return new AdaGradOptimizer(layer);
            case RMSPROP:
                return new RmsPropOptimizer(layer);
            case ADADELTA:
                return new AdaDeltaOptimizer(layer);   
            case ADAM:
                return new AdamOptimizer(layer);  
            default:
                throw new DeepNettsException("Unknown optimizer:" + type);
        }
    }        
    
    /**
     * Position of the row in the {@code index} argument of
     * {@link #calculateDeltaWeight(float, int...)}.
     */
    public final static int ROW_IDX=0;
    /**
     * Position of the column in the {@code index} argument of
     * {@link #calculateDeltaWeight(float, int...)}.
     */
    public final static int COL_IDX=1;
//    public final static int DEPTH_IDX=2;
//    public final static int FOURTH_DIM_IDX=3;
    
}
