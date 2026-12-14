package deepnetts.net.train.opt;

import deepnetts.net.layers.AbstractLayer;
import deepnetts.util.DeepNettsException;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.Tensor4D;
import deepnetts.tensor.TensorBase;
import java.io.Serializable;

/**
 * RMSprop: like {@link AdaGradOptimizer}, but keeps a moving average of
 * the squared gradients instead of their sum, so old gradients fade out
 * and the steps don't shrink to zero,
 * <pre>
 *   v = 0.9 * v + 0.1 * gradient^2
 *   change = -learningRate / sqrt(v + 1e-7) * gradient
 * </pre>
 * A learning rate of 0.001 is typical.
 *
 * @implNote In batch mode each sample of a batch counts as a separate
 * step, so the change of a batch grows with the batch size. {@code v}
 * starts as a copy of the layer's current weight changes, not as 0. After
 * a first training, some are negative, so training the same network again
 * makes the weights {@code NaN}.
 * @since 4.0.0
 */
public final class RmsPropOptimizer implements Optimizer, Serializable {

    private static final long serialVersionUID = 2804113940324244785L;
    
    /**
     * The global learning rate.
     *
     * @serial
     */
    private float learningRate; // global learning rate 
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
     * The moving average of the squared gradients of each bias.
     *
     * @serial
     */
    private final Tensor1D movAvgBiasSqrSum;
    /**
     * The decay rate of the moving average, 0.9.
     *
     * @serial
     */
    private float beta = 0.9f; // change constant below in formulas

    /**
     * A small number that prevents division by zero.
     *
     * @serial
     */
    private float eps = 1e-7f;
    
    /**
     * Creates this optimizer for the given layer, with the layer's current
     * learning rate.
     * 
     * @param layer the layer whose weights this optimizer changes; its
     *        weights must already exist
     */
    public RmsPropOptimizer(AbstractLayer layer) {
        this.learningRate = layer.getLearningRate();
        this.movAvgGradSqrSum = layer.getDeltaWeights().copy();   // mov avg of grads or grad squared
        this.movAvgBiasSqrSum = new Tensor1D(layer.getDeltaBiases().numElements());  
        
        if(movAvgGradSqrSum instanceof Tensor2D) {
            movAvgGradSqrSum2D = (Tensor2D)movAvgGradSqrSum;
        }        
        
        if(movAvgGradSqrSum instanceof Tensor4D) {
            movAvgGradSqrSum4D = (Tensor4D)movAvgGradSqrSum;
        }        
    }    
    

    /**
     * {@inheritDoc}
     * 
     * @throws DeepNettsException if {@code idxs} does not have 2 or 4
     *         indexes
     */
    @Override
    public float calculateDeltaWeight(final float grad, final int... idxs) {
        // TODO: divide by mean sqr http://www.cs.toronto.edu/~tijmen/csc321/slides/lecture_slides_lec6.pdf slide 29
        if (idxs.length == 2) {
            final float movAvgSum = beta * ((Tensor2D)movAvgGradSqrSum).get(idxs[ROW_IDX], idxs[COL_IDX]) +(1-beta) * grad * grad;
            final float deltaWeight = -(learningRate / ((float)Math.sqrt(movAvgSum+eps))) * grad;            
            ((Tensor2D)movAvgGradSqrSum).set(movAvgSum, idxs[ROW_IDX], idxs[COL_IDX]);
            return deltaWeight;
        }  else if (idxs.length==4) {
            final float movAvgSum = beta * movAvgGradSqrSum4D.get(idxs[0], idxs[1], idxs[2], idxs[3]) + (1-beta) * grad * grad;            
            final float deltaWeight = -(learningRate / ((float) Math.sqrt(movAvgSum+eps))) * grad;
            movAvgGradSqrSum4D.set(movAvgSum,idxs[0], idxs[1], idxs[2], idxs[3]);        
            return deltaWeight;
        } else {
            throw new DeepNettsException("Bad tensor index!");
        }
    }

    @Override
    public float calculateDeltaBias(float grad, int idx) {
        final float movAvgSum = beta * movAvgBiasSqrSum.get(idx) + (1-beta) * grad * grad;
        final float deltaBias = -(learningRate / ((float) Math.sqrt(movAvgSum+eps))) * grad;
        movAvgBiasSqrSum.set(movAvgSum, idx); 
        return deltaBias;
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