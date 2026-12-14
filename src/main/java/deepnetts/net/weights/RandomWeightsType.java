package deepnetts.net.weights;

/**
 * The names of the initialization methods in {@link RandomWeights}.
 *
 * @implNote Nothing in Deep Netts reads this enum yet; layers choose
 *           their method from the activation function.
 *           Its constants are on one line, so they can't have their own
 *           doc comments without a code change.
 * @since 4.0.0
 */
public enum RandomWeightsType {
    UNIFORM, GAUSSIAN, HE, XAVIER, WIDDROW_HOFF;
}
