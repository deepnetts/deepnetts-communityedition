package deepnetts.net.layers.activation;

import deepnetts.tensor.Tensor;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import deepnetts.util.DeepNettsException;
import java.util.function.Consumer;

/**
 * A function that a layer applies to each of its weighted sums, together
 * with its first derivative. Nonlinear activation functions are what let a
 * network learn more than linear relationships.
 *
 * <p>Layers create their function from an {@link ActivationType} with
 * {@link #create(ActivationType)}. You can also apply one to a tensor
 * directly:
 *
 * <pre>{@code
 * ActivationFunction relu = ActivationFunction.create(ActivationType.RELU);
 * Tensor1D t = new Tensor1D(-1f, 0.5f, 2f);
 * t.apply(relu);              // t is now [0, 0.5, 2]
 * relu.getPrime(0.5f);        // 1.0
 * }</pre>
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#activation-function">Activation function (glossary)</a>
 * @since 4.0.0
 */
public interface ActivationFunction extends Consumer<Tensor> {

    /**
     * Returns the value of this function for the input {@code x}.
     *
     * @param x the input, usually a neuron's weighted sum
     * @return the output {@code f(x)}
     */
    public float getValue(float x);

    /**
     * Applies this function to every element of one channel of the given
     * tensor, in place.
     *
     * <p>{@code channel} must be at least 0 and less than
     * {@code tensor.depth()}; otherwise the result is unspecified.
     *
     * @param tensor the tensor to change
     * @param channel the index of the channel
     */
    public void apply(Tensor3D tensor, int channel);

    /**
     * Applies this function to every element of one sample of the given
     * tensor, in place. The sample is the {@code (depth, rows, cols)} block at
     * index {@code batchIdx} of the fourth dimension.
     *
     * <p>{@code batchIdx} must be at least 0 and less than
     * {@code tensor.fourthDim()}; otherwise the result is unspecified.
     *
     * @param tensor the tensor to change
     * @param batchIdx the index of the sample
     */
    public void apply(Tensor4D tensor, int batchIdx);

    /**
     * Applies this function, in place, to the elements of the given tensor
     * from index {@code from}, inclusive, to index {@code to}, exclusive. The
     * indices are positions in {@link Tensor#getValues()}.
     *
     * <p>Layers use this method to split the work between threads.
     *
     * @param tensor the tensor to change
     * @param from the index of the first element to change
     * @param to the index after the last element to change
     */
    public void apply(Tensor tensor, int from, int to);

    /**
     * Applies this function to every element of the given tensor, in place.
     *
     * <p>The default implementation calls
     * {@code apply(tensor, 0, tensor.numElements())}.
     *
     * @param tensor the tensor to change
     * @see deepnetts.tensor.TensorBase#apply(ActivationFunction)
     */
    @Override
    public default void accept(Tensor tensor) {
        apply(tensor, 0, tensor.numElements());
    }

    /**
     * Returns the first derivative of this function, computed from its output
     * {@code y} rather than its input. Training uses it in backpropagation to
     * find how much each weight contributed to the error.
     *
     * <p>For example, the derivative of the sigmoid is {@code y * (1 - y)}, so
     * it needs only the output that the layer has already computed.
     *
     * @param y the output of this function, {@code y = getValue(x)}
     * @return the derivative of this function at {@code x}
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#backpropagation">Backpropagation (glossary)</a>
     */
    public float getPrime(float y);

    /**
     * Returns a new activation function of the given type.
     *
     * @apiNote Softmax is not available here: it depends on all the outputs of
     * a layer at once, so
     * {@link deepnetts.net.layers.SoftmaxOutputLayer SoftmaxOutputLayer}
     * computes it itself.
     *
     * @param type the type of the function
     * @return a new activation function, or {@code null} if {@code type} is
     *         {@link ActivationType#SOFTMAX SOFTMAX}
     * @throws NullPointerException if {@code type} is {@code null}
     */
    public static ActivationFunction create(ActivationType type) {
        switch (type) {
            case LINEAR:
                return new Linear();
            case RELU:
                return new Relu();
            case LEAKY_RELU:
                return new LeakyRelu();
            case SIGMOID:
                return new Sigmoid();
            case TANH:
                return new Tanh();
            case SOFTMAX:
                return null; // change this                
            default:
                throw new DeepNettsException("Unknown activation function:" + type);
        }
    }

}
