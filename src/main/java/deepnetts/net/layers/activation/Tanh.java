package deepnetts.net.layers.activation;

import deepnetts.core.DeepNetts;
import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import java.io.Serializable;

/**
 * The hyperbolic tangent: {@code y = (exp(2x) - 1) / (exp(2x) + 1)}, which
 * squashes any input into the range -1 to 1. Its derivative is
 * {@code 1 - y * y}.
 *
 * <p>Tanh is like the sigmoid, but centered on 0, which often helps hidden
 * layers learn faster. Like the sigmoid, its derivative is close to 0 for
 * inputs far from 0.
 *
 * @implNote Inputs are limited to the range -8.5 to 8.5 before the
 * calculation, to avoid overflow. This doesn't change the result in
 * {@code float} precision.
 *
 * @see ActivationType#TANH
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#tanh">Tanh (glossary)</a>
 * @since 4.0.0
 */
public final class Tanh implements ActivationFunction, Serializable {
        
    /**
     * Returns the hyperbolic tangent of {@code x}.
     *
     * @param x the input
     * @return the output, from -1 to 1
     */
    @Override
    public float getValue(float x) {
       if (x > 8.5f) x=8.5f;
       if (x < -8.5f) x=-8.5f;
       
       final float e2x = (float)Math.exp(2*x);   
       return (e2x-1) / (e2x+1); // calculate tanh 
    }

    /**
     * Returns {@code 1 - y * y}.
     *
     * @param y the output of this function
     * @return the derivative
     */
    @Override
    public float getPrime(final float y) {
        return (1-y*y);
    }
    
    @Override
    public void apply(final Tensor3D tensor, final int channel) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();
        final int chSize = tensor.rows() * tensor.cols();
        final int chStartIdx = chSize * channel;
        final int chEndIdx = chStartIdx + chSize;
        for(int i=chStartIdx; i<chEndIdx; i++) {
            if (values[i] > 8.5f) values[i]=8.5f;
            if (values[i] < -8.5f) values[i]=-8.5f;
            final float e2x = (float)Math.exp(2*values[i]);    
            values[i] = (e2x-1) / (e2x+1); // calculate tanh
        }            
    }
    
    @Override
    public void apply(final Tensor4D tensor, final int batchIdx) {
        final float[] values = tensor.getValues();
        final int batchSize = tensor.depth() *  tensor.rows() * tensor.cols();
        final int batchStartIdx = batchSize * batchIdx;
        final int batchEndIdx = batchStartIdx + batchSize;
        for(int i=batchStartIdx; i<batchEndIdx; i++) {
            if (values[i] > 8.5f) values[i]=8.5f;
            if (values[i] < -8.5f) values[i]=-8.5f;
            final float e2x = (float)Math.exp(2*values[i]);    
            values[i] = (e2x-1) / (e2x+1); // calculate tanh
        }
    }       
    
    /**
     * Applies this function, in place, to the elements of the given tensor from
     * index {@code from}, inclusive, to index {@code to}, exclusive.
     *
     * @implNote If {@link deepnetts.core.DeepNetts#useVectorAPI()} returns
     * {@code true}, this method does nothing, and neither does
     * {@link #accept(Tensor)}.
     *
     * @param tensor the tensor to change
     * @param from the index of the first element to change
     * @param to the index after the last element to change
     */
    @Override
    public void apply(Tensor tensor, int from, int to) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        
        if (DeepNetts.getInstance().useVectorAPI()) {           
   //         vectorizationImpl.tanh(tensor);
            return;
        }
        
        final float[] values = tensor.getValues();

        for(int i=from; i<to; i++) {
            if (values[i] > 8.5f) values[i]=8.5f;
            if (values[i] < -8.5f) values[i]=-8.5f;            
            final float e2x = (float)Math.exp(2*values[i]);    
            values[i] = (e2x-1) / (e2x+1); // calculate tanh
       }
    }     
    
    
//    private void applyVectorized(Tensor tensor){
//    
//        int upperBound = SPECIES.loopBound(tensor.numElements());
//        
//        final float[] values = tensor.getValues();
//        
//        for (int offset = 0; offset < upperBound; offset+= vecLen) {
//            FloatVector v = FloatVector.fromArray(SPECIES, values, offset);
//            v.lanewise(VectorOperators.TANH).intoArray(values, offset);
//        }
//        
//        for (int i = upperBound; i < tensor.numElements(); i++) {
//            values[i] = (float) Math.tanh(values[i]);
//        }
//    
//    }
}
