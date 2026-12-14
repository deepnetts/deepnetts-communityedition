package deepnetts.net.layers.activation;

import deepnetts.core.DeepNetts;
import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import java.io.Serializable;

/**
 * The sigmoid (logistic) function: {@code y = 1 / (1 + exp(-x))}, which
 * squashes any input into the range 0 to 1. Its derivative is
 * {@code y * (1 - y)}.
 *
 * <p>Use it in the output layer for binary classification, where the output
 * is read as the probability of the positive class.
 *
 * <p>For inputs far from 0, the output is close to 0 or 1 and the derivative
 * is close to 0, so training slows down. This is why hidden layers usually
 * use {@link Relu} instead.
 *
 * @see ActivationType#SIGMOID
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#sigmoid">Sigmoid (glossary)</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#vanishing-gradient">Vanishing gradient (glossary)</a>
 * @since 4.0.0
 */
public final class Sigmoid implements ActivationFunction, Serializable {
// 	https://shaktiwadekar.medium.com/how-to-avoid-numerical-overflow-in-sigmoid-function-numerically-stable-sigmoid-function-5298b14720f6
// https://stackoverflow.com/questions/51976461/optimal-way-of-defining-a-numerically-stable-sigmoid-function-for-a-list-in-pyth


    
    /*
        Numerical stability 
        if x == 89 y = infinity 
        x mora biti manje od 89 da bi bla numericki stabilna za X > 0
        if x >104 onda e^-x=0 
        if x < -88 then e^-x = infinity // ova mi je problematicna
     */
    /**
     * Returns {@code 1 / (1 + exp(-x))}.
     *
     * @param x the input
     * @return the output, from 0 to 1
     */
    @Override
    public float getValue(final float x) {
        //if (x < -88) return 0.9999f;
        //else if (x > 104) return 0.9999f;

        return 1 / (1 + (float) Math.exp(-x));
    }

    /**
     * Returns {@code y * (1 - y)}, which is at most 0.25.
     *
     * @param y the output of this function
     * @return the derivative
     */
    @Override
    public float getPrime(final float y) {
        return y * (1 - y);
    }

    @Override
    public void apply(final Tensor3D tensor, final int channel) { // ovde je problem kada se paralelizuju trebao bih da imam from to idx, ili da ide posle kad zavrse threadovi da cekaju
        final float[] values = tensor.getValues();
        final int chSize = tensor.rows() * tensor.cols();
        final int chStartIdx = chSize * channel;
        final int chEndIdx = chStartIdx + chSize;
        for (int i = chStartIdx; i < chEndIdx; i++) {
            values[i] = 1 / (1 + (float) Math.exp(-values[i]));
        }
    }

    @Override
    public void apply(final Tensor4D tensor, final int batchIdx) {
        final float[] values = tensor.getValues();
        final int batchSize = tensor.depth() * tensor.rows() * tensor.cols();
        final int batchStartIdx = batchSize * batchIdx;
        final int batchEndIdx = batchStartIdx + batchSize;
        for (int i = batchStartIdx; i < batchEndIdx; i++) {
            values[i] = 1 / (1 + (float) Math.exp(-values[i]));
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
        //   vectorizationImpl.sigmoid(tensor);
            return;
        }

        final float[] values = tensor.getValues();

        for (int i = from; i < to; i++) {
            values[i] = 1 / (1 + (float) Math.exp(-values[i]));
        }
    }

//    private void applyVectorized(Tensor tensor) {
//
//        int upperBound = SPECIES.loopBound(tensor.numElements());
//
//        final float[] values = tensor.getValues();
//        FloatVector onesVector = FloatVector.broadcast(SPECIES, 1.0f);
//
//        // s(x) = 1 / ( 1 + e^(-x))
//        for (int offset = 0; offset < upperBound; offset += vecLen) {
//            FloatVector v = FloatVector.fromArray(SPECIES, values, offset);
//            // neg = -x
//            FloatVector vNegative = v.neg();
//            // exp(x) = e^x
//            FloatVector exp = vNegative.lanewise(VectorOperators.EXP);
//            FloatVector sigmoid = onesVector.div(exp.add(1.0f));
//            sigmoid.intoArray(values, offset);
//        }
//
//        for (int i = upperBound; i < tensor.numElements(); i++) {
//            values[i] = 1 / (1 + (float) Math.exp(-values[i]));
//        }
//    }

}
