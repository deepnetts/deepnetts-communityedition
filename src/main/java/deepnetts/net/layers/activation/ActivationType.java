package deepnetts.net.layers.activation;

import deepnetts.net.layers.SoftmaxOutputLayer;

/**
 * The types of activation function that a layer can use. Pass one to a
 * network builder to choose the function of a layer.
 *
 * @see ActivationFunction#create(ActivationType)
 * @see <a href="https://www.deepnetts.com/cookbook/lectures/04-model-development/#7-match-output-activation-and-loss">Choosing the output activation (lecture)</a>
 * @since 4.0.0
 */
public enum ActivationType {
    
    /**
     * Returns its input unchanged: {@code y = x}. Use it in the output layer
     * for regression, where the output can be any number.
     *
     * @see Linear
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#linear-activation">Linear activation (glossary)</a>
     * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#regression">Regression model (developer guide)</a>
     */
    LINEAR,
    
    /**
     * Squashes its input into the range 0 to 1. Use it in the output layer for
     * binary classification, where the output is read as a probability.
     *
     * @see Sigmoid
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#sigmoid">Sigmoid (glossary)</a>
     * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#binary-classification">Binary classifier (developer guide)</a>
     */
    SIGMOID,
    
    
    /**
     * Hyperbolic tangent: squashes its input into the range -1 to 1. Used in
     * hidden layers.
     *
     * @see Tanh
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#tanh">Tanh (glossary)</a>
     */
    TANH,
    /**
     * Rectified linear unit: returns 0 for negative inputs and the input itself
     * otherwise. The default for hidden layers.
     *
     * @see Relu
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#rectified-linear-unit-relu">ReLU (glossary)</a>
     */
    RELU,
    /**
     * Like {@link #RELU}, but multiplies negative inputs by 0.01 instead of
     * returning 0, so that neurons with negative inputs still learn.
     *
     * @see LeakyRelu
     */
    LEAKY_RELU,
    
    /**
     * Turns the outputs of a layer into probabilities that sum to 1. Use it in
     * the output layer for multiclass classification.
     *
     * <p>Use it only for the output layer. Network builders then create a
     * {@link SoftmaxOutputLayer};
     * {@link ActivationFunction#create(ActivationType)} returns {@code null}
     * for this type.
     *
     * @see <a href="https://www.deepnetts.com/cookbook/glossary/#softmax">Softmax (glossary)</a>
     * @see <a href="https://www.deepnetts.com/cookbook/developer-guide/creating-model/#multiclass-classification">Multiclass classifier (developer guide)</a>
     */
    SOFTMAX;   
}