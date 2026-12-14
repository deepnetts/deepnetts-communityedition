package deepnetts.net.layers;

import deepnetts.tensor.Tensor;

/**
 * A layer of a neural network: it computes outputs in the forward pass and
 * errors in the backward pass.
 *
 * <p>All layers in this package extend {@link AbstractLayer}, which adds
 * the connections to other layers, the weights and the training settings.
 *
 * @param <O> the type of the output tensor
 * @see AbstractLayer
 * @since 4.0.0
 */
public interface Layer<O extends Tensor> extends Forward, Backward {

    /**
     * Computes the outputs of this layer from its inputs.
     */
    @Override
    public void forward();

    /**
     * Computes the errors (deltas) of this layer from the errors of the next
     * layer, and the weight changes, which
     * {@link AbstractLayer#applyWeightChanges()} applies.
     */
    @Override
    public void backward();

    /**
     * Returns the outputs of this layer. The tensor is not a copy: the next
     * forward pass overwrites it, and the next layer reads it as its inputs.
     *
     * @return the outputs of this layer
     */
    public O getOutputs();

    /**
     * Returns the errors (deltas) of this layer from the last backward pass:
     * how much each output contributed to the network's error. The previous
     * layer reads them in its own backward pass.
     *
     * @return the deltas of this layer, with the same shape as the outputs
     */
    public O getDeltas();

}