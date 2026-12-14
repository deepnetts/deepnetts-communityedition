   package deepnetts.net.train.opt;

import deepnetts.net.layers.AbstractLayer;
import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.Tensor4D;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;


/**
 * Gradient descent with momentum: each step also repeats part of the
 * previous step,
 * <pre>
 *   change = -learningRate * gradient + momentum * previousChange
 * </pre>
 * Like a ball rolling downhill, it speeds up on long slopes and smooths
 * out zigzags. The previous changes are the layer's
 * {@code prevDeltaWeights} and {@code prevDeltaBiases}, which the layer
 * saves in {@code applyWeightChanges}.
 *
 * <p>Set the momentum on the trainer, usually to 0.9; the default is 0.5.
 *
 * @implNote In batch mode the momentum term is added once per sample, so
 * a batch of {@code n} samples adds {@code n * momentum * previousChange}.
 * With momentum 0.9 and 4 samples, the previous step is repeated 3.6
 * times, which makes training unstable.
 * @since 4.0.0
 */
public final class MomentumOptimizer implements Optimizer, Serializable {
   
    private static final long serialVersionUID = 6936741415174730939L;
    
    /**
     * The fraction of the previous change that is added to each step.
     *
     * @serial
     */
    private final float momentum;
    /**
     * The learning rate.
     *
     * @serial
     */
    private float learningRate;    

    /**
     * The layer's previous weight changes (shared, not a copy).
     *
     * @serial
     */
    private final TensorBase prevDeltaWeights;
    /**
     * {@code prevDeltaWeights} as a {@code Tensor2D}, or {@code null}.
     *
     * @serial
     */
    private Tensor2D prevDeltaWeights2D;    
    /**
     * {@code prevDeltaWeights} as a {@code Tensor4D}, or {@code null}.
     *
     * @serial
     */
    private Tensor4D prevDeltaWeights4D;    
    /**
     * The layer's previous bias changes (shared, not a copy).
     *
     * @serial
     */
    private final Tensor1D prevDeltaBiases;

    // https://machinelearningmastery.com/gradient-descent-with-momentum-from-scratch/
    // https://www.scaler.com/topics/momentum-based-gradient-descent/

   
    /**
     * Creates this optimizer for the given layer, with the layer's current
     * learning rate and momentum.
     * 
     * @param layer the layer whose weights this optimizer changes; its
     *        weights must already exist
     */
    public MomentumOptimizer(AbstractLayer layer) { // <O, W>
        this.learningRate = layer.getLearningRate();
        this.momentum = layer.getMomentum();
        this.prevDeltaWeights = layer.getPrevDeltaWeights();
        
        if(prevDeltaWeights instanceof Tensor2D) {
            prevDeltaWeights2D = (Tensor2D)prevDeltaWeights;
        }        
        
        if(prevDeltaWeights instanceof Tensor4D) {
            prevDeltaWeights4D = (Tensor4D)prevDeltaWeights;
        }
        this.prevDeltaBiases = layer.getPrevDeltaBiases();
    }
    
    /**
     * {@inheritDoc}
     * 
     * @throws IllegalStateException if {@code idxs} does not have 2 or 4
     *         indexes
     */
    @Override
    public float calculateDeltaWeight(final float grad, final int... idxs) {
        if (idxs.length==2)
            return -learningRate * grad + momentum * prevDeltaWeights2D.get(idxs[ROW_IDX], idxs[COL_IDX]); 
        else if (idxs.length==4) {
            final float dWeight = -learningRate * grad + momentum * prevDeltaWeights4D.get(idxs[0], idxs[1], idxs[2], idxs[3]);
            return dWeight;
        }
        else
            throw new IllegalStateException("Delta weight tensor dimensins error!");
    }
    
    /**
     * {@inheritDoc}
     * 
     * @implNote This method also multiplies the layer's previous weight
     * changes by the momentum, in place.
     */
    @Override
    public TensorBase calculateDeltaWeight(TensorBase grad) {
        // grad su kopije 
        return grad.multiply(-learningRate).add(prevDeltaWeights.multiply(momentum));
        
    }    

    @Override
    public float calculateDeltaBias(float grad, int idx) {
         return -learningRate * grad + momentum * prevDeltaBiases.get(idx);
    }
    
    @Override
    public void setLearningRate(float learningRate) {
        this.learningRate = learningRate;
    }    

    /**
     * {@inheritDoc}
     * 
     * @implNote This method also multiplies the layer's previous bias changes
     * by the momentum, in place.
     */
    @Override
    public Tensor1D calculateDeltaBias(Tensor1D grad) {
        return (Tensor1D)grad.multiply(-learningRate).add((Tensor1D)prevDeltaBiases.multiply(momentum));
    }

}