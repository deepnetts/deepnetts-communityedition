package deepnetts.net.layers;

import deepnetts.net.Mode;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.train.opt.OptimizerType;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.TensorBase;
import deepnetts.util.RandomGenerator;

/**
 * A layer that randomly drops outputs of the previous layer during training,
 * which reduces
 * <a href="https://www.deepnetts.com/cookbook/glossary/#overfitting">overfitting</a>.
 * It has no weights, and works like {@code nn.Dropout} in PyTorch.
 *
 * <p>In {@linkplain Mode#TRAIN training mode}, each output of the previous
 * layer is set to 0 with the given probability, and the others are multiplied
 * by {@code 1 / (1 - rate)}, so that their sum stays about the same. In
 * predictions, the outputs are passed on unchanged.
 *
 * <p>Example, which drops 20% of the outputs of the hidden layer:
 * <pre>{@code
 * FeedForwardNetwork net = FeedForwardNetwork.builder()
 *         .addInputLayer(4)
 *         .addFullyConnectedLayer(16, ActivationType.RELU)
 *         .addDropoutLayer(0.2f)
 *         .addOutputLayer(3, ActivationType.SOFTMAX)
 *         .build();
 * }</pre>
 *
 * @see deepnetts.net.train.BackpropagationTrainer#setDropout(float)
 * @since 4.0.5
 */
public class DropoutLayer extends FullyConnectedLayer { // because the other layers accept only known types as neighbours

    private static final long serialVersionUID = 1L;

    /**
     * The probability that an output is set to 0 in training mode.
     *
     * @serial
     */
    private float rate;
    /**
     * What each output is multiplied by: 0 if it is dropped, otherwise
     * {@code 1 / (1 - rate)}. Set by the forward pass, and used by the
     * backward pass.
     */
    private transient TensorBase mask;

    /**
     * Creates a dropout layer. Its size is set by {@link #init()}.
     *
     * @param rate the probability of dropping an output
     * @throws IllegalArgumentException if {@code rate} is less than 0, or is 1
     *         or more
     */
    public DropoutLayer(float rate) {
        super(1, ActivationType.LINEAR);
        setDropout(rate);
    }

    /**
     * Sets the size of this layer to the size of the previous layer, and
     * creates the outputs and deltas.
     *
     * @implNote The previous layer computes its deltas as
     * {@code weights^T * deltas} of this layer. So the backward pass writes the
     * gradients into {@code weights}, with one row per sample, and
     * {@code deltas} is an identity matrix that never changes.
     */
    @Override
    public void init() {
        inputs = prevLayer.getOutputs();
        width = prevLayer.getWidth();

        if (inputs instanceof Tensor2D) { // batch mode
            batchMode = true;
            batchSize = ((Tensor2D) inputs).cols();
            outputs = new Tensor2D(width, batchSize);
            deltas = new Tensor2D(batchSize, batchSize);
        } else {
            batchMode = false;
            batchSize = 1;
            outputs = new Tensor1D(width);
            deltas = new Tensor1D(1);
        }

        weights = new Tensor2D(batchSize, width);
        for (int batchIdx = 0; batchIdx < batchSize; batchIdx++) {
            deltas.getValues()[batchIdx * batchSize + batchIdx] = 1;
        }

        nextLayer.inputs = outputs; // needed when this layer is added to a network that is already built

        initTransientFields();
    }

    /**
     * Creates the mask, which is not saved with the network.
     */
    @Override
    public void initTransientFields() {
        mask = outputs instanceof Tensor2D ? new Tensor2D(width, weights.rows()) : new Tensor1D(width);
    }

    /**
     * Copies the previous layer's outputs into the outputs of this layer. In
     * training mode, it then applies dropout with a new random mask.
     */
    @Override
    public void forward() {
        inputs = prevLayer.getOutputs();
        outputs.copyFrom(inputs);

        if (mode == Mode.TRAIN) {
            final float scale = 1 / (1 - rate); // inverted dropout
            final float[] maskValues = mask.getValues();
            for (int i = 0; i < maskValues.length; i++) {
                maskValues[i] = RandomGenerator.getDefault().nextFloat() < rate ? 0 : scale;
            }
            outputs.multiplyElementWise(mask);
        }
    }

    /**
     * Computes the gradients for the previous layer from the weights and
     * deltas of the next layer, with the mask of the last forward pass.
     */
    @Override
    public void backward() {
        final Tensor2D nextLayerWeights = (Tensor2D) nextLayer.weights;
        final float[] nextLayerDeltas = nextLayer.deltas.getValues(); // one column per sample
        final int nextWidth = nextLayerWeights.rows();
        final float[] maskValues = mask.getValues();

        for (int batchIdx = 0; batchIdx < weights.rows(); batchIdx++) {
            for (int outIdx = 0; outIdx < width; outIdx++) {   // for every output of this layer
                float grad = 0;
                for (int ndIdx = 0; ndIdx < nextWidth; ndIdx++) { // iterate all deltas from next layer
                    grad += nextLayerWeights.get(ndIdx, outIdx) * nextLayerDeltas[batchIdx * nextWidth + ndIdx];
                }
                weights.set(grad * maskValues[batchIdx * width + outIdx], batchIdx, outIdx); // the same mask as in forward
            }
        }
    }

    /**
     * Does nothing: this layer has no weights to optimize.
     *
     * @param optType ignored
     */
    @Override
    public void setOptimizerType(OptimizerType optType) {
        // does nothing here
    }

    /**
     * Does nothing: this layer has no weights.
     */
    @Override
    public void applyWeightChanges() {
        // does nothing - no weights
    }

    /**
     * Returns 0, because this layer has no weights.
     *
     * @return 0
     */
    @Override
    public float getL1WeightSum() {
        return 0;
    }

    /**
     * Returns 0, because this layer has no weights.
     *
     * @return 0
     */
    @Override
    public float getL2WeightSum() {
        return 0;
    }

    /**
     * Returns the dropout rate.
     *
     * @return the probability that an output is dropped in training mode
     */
    @Override
    public float getDropout() {
        return rate;
    }

    /**
     * Sets the dropout rate.
     *
     * @param dropout the probability of dropping an output, or 0 for no
     *        dropout
     * @throws IllegalArgumentException if {@code dropout} is less than 0, or
     *         is 1 or more
     */
    @Override
    public final void setDropout(float dropout) {
        if (!(dropout >= 0 && dropout < 1)) {
            throw new IllegalArgumentException("Dropout must be at least 0 and less than 1 : " + dropout);
        }
        this.rate = dropout;
    }

    /**
     * Returns a description of this layer, such as
     * {@code Dropout Layer { rate:0.2 }}.
     *
     * @return a description of this layer
     */
    @Override
    public String toString() {
        return "Dropout Layer { rate:" + rate + " }";
    }
}
