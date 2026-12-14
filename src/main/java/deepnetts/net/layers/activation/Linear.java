package deepnetts.net.layers.activation;

import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import java.io.Serializable;

/**
 * The linear activation function: {@code y = slope * x}, with a slope of 1
 * by default, so the input passes through unchanged.
 *
 * <p>Use it in the output layer for regression, where the output can be any
 * number. Layers without weights, such as pooling layers, also use it.
 *
 * @see ActivationType#LINEAR
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#linear-activation">Linear activation (glossary)</a>
 * @since 4.0.0
 */
public final class Linear implements ActivationFunction, Serializable {
    
    /**
     * The factor that each input is multiplied by.
     *
     * @serial
     */
    final int slope;

    /**
     * Creates a linear function with a slope of 1.
     */
    public Linear() {
        this.slope = 1;
    }    
    
    /**
     * Creates a linear function with the given slope.
     *
     * @param slope the factor that each input is multiplied by
     */
    public Linear(int slope) {
        this.slope = slope;
    }
    
    /**
     * Returns {@code slope * x}.
     *
     * @param x the input
     * @return {@code slope * x}
     */
    @Override
    public float getValue(final float x) {
        return slope * x;
    }

    /**
     * Returns the slope, which is the derivative for every input.
     *
     * @param y the output of this function; not used
     * @return the slope
     */
    @Override
    public float getPrime(final float y) {
        return slope;
    }    
    
    @Override
    public void apply(final Tensor3D tensor, final int channel) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();
        final int chSize = tensor.rows() * tensor.cols();
        final int chStartIdx = chSize * channel;
        final int chEndIdx = chStartIdx + chSize;
        for(int i=chStartIdx; i<chEndIdx; i++) {
            values[i] = slope * values[i];
        }
    }
    
    @Override
    public void apply(final Tensor4D tensor, final int batchIdx) {
        final float[] values = tensor.getValues();
        final int batchSize = tensor.depth() *  tensor.rows() * tensor.cols();
        final int batchStartIdx = batchSize * batchIdx;
        final int batchEndIdx = batchStartIdx + batchSize;
        for(int i=batchStartIdx; i<batchEndIdx; i++) {
            values[i] = slope * values[i];
        }
    }    
    
    
    @Override
    public void apply(Tensor tensor, int from, int to) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();

        for(int i=from; i<to; i++) {
            values[i] = slope * values[i];
        }
    }       
}