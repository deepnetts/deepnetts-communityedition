package deepnetts.net.layers.activation;

import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import java.io.Serializable;

/**
 * The softsign function: {@code y = x / (1 + |x|)}, which squashes any input
 * into the range -1 to 1, like {@link Tanh} but more gently.
 *
 * <p>There is no {@link ActivationType} for softsign, so network builders
 * cannot use it.
 *
 * @since 4.0.0
 */
public final class SoftSign implements ActivationFunction, Serializable {

    /**
     * Returns {@code x / (1 + |x|)}.
     *
     * @param x the input
     * @return the output, from -1 to 1
     */
    @Override
    public float getValue(final float x) {
       return x / (1 + Math.abs(x));
    }

    /**
     * Returns the derivative {@code 1 / (1 + |x|)²} for the input {@code x}.
     *
     * <p>Unlike every other activation function, this method takes the
     * <em>input</em> {@code x}, not the output {@code y}.
     *
     * @param x the input of this function
     * @return the derivative at {@code x}
     */
    @Override
    public float getPrime(final float x) {
        return 1/(float)Math.pow( (Math.abs(x)+1), 2);
    }
    
    @Override
    public void apply(final Tensor3D tensor, final int channel) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();
        final int chSize = tensor.rows() * tensor.cols();
        final int chStartIdx = chSize * channel;
        final int chEndIdx = chStartIdx + chSize;
        for(int i=chStartIdx; i<chEndIdx; i++) {
            values[i] = values[i] / (1 + Math.abs(values[i]));
        }            
    }
    
    @Override
    public void apply(final Tensor4D tensor, final int batchIdx) {
        final float[] values = tensor.getValues();
        final int batchSize = tensor.depth() *  tensor.rows() * tensor.cols();
        final int batchStartIdx = batchSize * batchIdx;
        final int batchEndIdx = batchStartIdx + batchSize;
        for(int i=batchStartIdx; i<batchEndIdx; i++) {
            values[i] = values[i] / (1 + Math.abs(values[i]));
        }
    }    
    
    @Override
    public void apply(Tensor tensor, int from, int to) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();

        for(int i=from; i<to; i++) {           
            values[i] = values[i] / (1 + Math.abs(values[i]));
       }
    }     
    
}
