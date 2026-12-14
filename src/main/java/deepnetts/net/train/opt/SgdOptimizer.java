package deepnetts.net.train.opt;

import deepnetts.net.layers.AbstractLayer;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;

/**
 * Stochastic gradient descent: each weight moves against its gradient,
 * {@code change = -learningRate * gradient}. It keeps no state.
 *
 * <p>Biases use a separate learning rate, which starts equal to the
 * weights' learning rate.
 *
 * @implNote {@link #setLearningRate(float)} changes only the weights'
 * learning rate, so learning rate decay does not reach the biases.
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#gradient-descent">Glossary: gradient descent</a>
 * @since 4.0.0
 */
public final class SgdOptimizer implements Optimizer, Serializable  {

    private static final long serialVersionUID = 7408169634780483572L;
        
    /**
     * The learning rate for the weights.
     *
     * @serial
     */
    private float learningRate;
    /**
     * The learning rate for the biases.
     *
     * @serial
     */
    private float biasLearningRate;
    
    /**
     * Creates this optimizer for the given layer, with the layer's current
     * learning rate, for both weights and biases.
     * 
     * @param layer the layer whose weights this optimizer changes; its
     *        weights must already exist
     */
    public SgdOptimizer(AbstractLayer layer) {
        this.learningRate = layer.getLearningRate();
        this.biasLearningRate = this.learningRate;
    }
    
    @Override
    public float calculateDeltaWeight(final float gradient, final int... index) {
        return -learningRate * gradient;
    }

    @Override
    public float calculateDeltaBias(float gradient, int idx) {
        return -biasLearningRate * gradient;
    }
    
    /**
     * Sets the learning rate for the weights. The biases keep their own
     * learning rate.
     * 
     * @param learningRate the new learning rate for the weights
     */
    @Override
    public void setLearningRate(float learningRate) {
        this.learningRate = learningRate;
    }    

    /**
     * Returns the learning rate for the weights.
     * 
     * @return the learning rate
     */
    public float getLearningRate() {
        return learningRate;
    }    
    
    /**
     * Sets the learning rate for the biases.
     * 
     * @param biasLearningRate the new learning rate for the biases
     */
    public void setBiasLearningRate(float biasLearningRate) {
        this.biasLearningRate = biasLearningRate;
    }
    
    /**
     * Returns the learning rate for the biases.
     * 
     * @return the bias learning rate
     */
    public float getBiasLearningRate() {
        return biasLearningRate;
    }    


    /**
     * {@inheritDoc}
     * 
     * @implNote This method uses the weights' learning rate, not the bias
     * learning rate.
     */
    @Override
    public Tensor1D calculateDeltaBias(Tensor1D grad) {
         grad.multiply(-learningRate);
         return grad;
    }

    @Override
    public TensorBase calculateDeltaWeight(TensorBase grad) {
        return grad.multiply(-learningRate);
    }
   
}