package deepnetts.net.layers.activation;

import deepnetts.core.DeepNetts;
import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import java.io.Serializable;

/**
 * The leaky rectified linear unit: {@code y = x} for {@code x >= 0}, and
 * {@code y = 0.01 * x} otherwise.
 *
 * <p>Unlike {@link Relu}, its derivative is never 0, so a neuron whose
 * inputs are all negative still learns instead of getting stuck at 0.
 *
 * @implNote The constructor parameter {@code a} only changes
 * {@link #getPrime(float)}. {@link #getValue(float)} and the {@code apply}
 * methods always use 0.01.
 *
 * @see ActivationType#LEAKY_RELU
 * @see <a href="https://ai.stanford.edu/~amaas/papers/relu_hybrid_icml2013_final.pdf">Maas
 *      et al., Rectifier Nonlinearities Improve Neural Network Acoustic
 *      Models (2013)</a>
 * @since 4.0.0
 */
public final class LeakyRelu implements ActivationFunction, Serializable {

        
    /**
     * The derivative for negative inputs.
     *
     * @serial
     */
    private final float a;

    /**
     * Creates a leaky ReLU with a slope of 0.01 for negative inputs.
     */
    public LeakyRelu() {
        this.a = 0.01f;
    }

    /**
     * Creates a leaky ReLU whose derivative for negative inputs is {@code a}.
     * See the implementation note in the class description.
     *
     * @param a the derivative for negative inputs, used by
     *        {@link #getPrime(float)}
     */
    public LeakyRelu(float a) {
        this.a = a;
    }

    /**
     * Returns {@code x} if it is 0 or more, and {@code 0.01 * x} otherwise.
     *
     * @param x the input
     * @return the output
     */
    @Override
    public float getValue(final float x) {
        return (x >= 0 ? x : 0.01f * x);
    }

    /**
     * Returns 1 if {@code y} is positive, and {@code a} otherwise.
     *
     * @param y the output of this function
     * @return the derivative: 1 or {@code a}
     */
    @Override
    public float getPrime(final float y) {
        return (y > 0 ? 1 : a);
    }

    @Override
    public void apply(final Tensor3D tensor, final int channel) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();
        final int chSize = tensor.rows() * tensor.cols();
        final int chStartIdx = chSize * channel;
        final int chEndIdx = chStartIdx + chSize;
        for (int i = chStartIdx; i < chEndIdx; i++) {
            values[i] = (values[i] >= 0 ? values[i] : 0.01f * values[i]);
        }
    }

    @Override
    public void apply(final Tensor4D tensor, final int batchIdx) {
        final float[] values = tensor.getValues();
        final int batchSize = tensor.depth() * tensor.rows() * tensor.cols();
        final int batchStartIdx = batchSize * batchIdx;
        final int batchEndIdx = batchStartIdx + batchSize;
        for (int i = batchStartIdx; i < batchEndIdx; i++) {
            values[i] = (values[i] >= 0 ? values[i] : 0.01f * values[i]);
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
       //     vectorizationImpl.leakyRelu(tensor, a);
            return;
        }
        final float[] values = tensor.getValues();

        for (int i = from; i < to; i++) {
            values[i] = (values[i] >= 0 ? values[i] : 0.01f * values[i]);
        }
    }

//    private void applyVectorized(Tensor tensor) {
//
//        int upperBound = SPECIES.loopBound(tensor.numElements());
//
//        FloatVector alphaVector = FloatVector.broadcast(SPECIES, a);
//
//        final float[] values = tensor.getValues();
//
//        for (int offset = 0; offset < upperBound; offset += vecLen) {
//            FloatVector v = FloatVector.fromArray(SPECIES, values, offset);
//            VectorMask<Float> mask = v.compare(VectorOperators.LT, 0.0f);
//            FloatVector scaled = v.mul(alphaVector);
//            FloatVector result = v.blend(scaled, mask);
//            result.intoArray(values, offset);
//        }
//
//        for (int i = upperBound; i < tensor.numElements(); i++) {
//            values[i] = values[i] > 0 ? values[i] : a * values[i];
//        }
//    }

}
