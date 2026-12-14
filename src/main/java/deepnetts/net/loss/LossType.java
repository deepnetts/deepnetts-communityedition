package deepnetts.net.loss;

/**
 * The loss functions a network builder can create. Pass one to the
 * builder's {@code lossFunction} method.
 *
 * @see LossFunction
 * @since 4.0.0
 */
public enum LossType {
    /**
     * Mean squared error, for regression. The builders create a
     * {@link MeanSquaredErrorLoss}.
     */
    MEAN_SQUARED_ERROR("MEAN_SQUARED_ERROR"),

    /**
     * Cross-entropy, for classification. The builders create a
     * {@link BinaryCrossEntropyLoss} if the network has one output, and a
     * {@link CrossEntropyLoss} otherwise.
     */
    CROSS_ENTROPY("CROSS_ENTROPY");

    private final String name;

    private LossType(String name) {
        this.name = name;
    }

    /**
     * Checks whether the given text is the name of this constant.
     * 
     * @param otherName the text to compare, such as {@code "CROSS_ENTROPY"}
     * @return {@code true} if it equals the name, case-sensitively
     */
    public boolean equalsName(String otherName) {
        return name.equals(otherName);
    }

    /**
     * Returns the loss type implemented by the given class. Used when a model
     * is saved as JSON.
     * 
     * @param lossClass a loss function class
     * @return {@code MEAN_SQUARED_ERROR} for {@code MeanSquaredErrorLoss};
     *         {@code CROSS_ENTROPY} for {@code CrossEntropyLoss} and
     *         {@code BinaryCrossEntropyLoss}
     * @throws RuntimeException if the class is not one of these three
     */
    public static LossType of(Class lossClass) {
        if (lossClass.equals(MeanSquaredErrorLoss.class)) {
            return MEAN_SQUARED_ERROR;
        } else if (lossClass.equals(CrossEntropyLoss.class) || lossClass.equals(BinaryCrossEntropyLoss.class)) {
            return CROSS_ENTROPY;
        }

       throw new RuntimeException("Unknown loss type!");
    }

    /**
     * Returns the name of this constant, such as {@code "CROSS_ENTROPY"}.
     * 
     * @return the name
     */
    @Override
    public String toString() {
       return this.name;
    }
}