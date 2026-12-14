package deepnetts.net.layers;

/**
 * The types of layer, as written to and read from JSON model files.
 *
 * <p>Only these layer types can be saved to JSON.
 *
 * @see deepnetts.util.FileIO
 * @since 4.0.0
 */
public enum LayerType {
    /**
     * An {@link InputLayer}.
     */
    INPUT("INPUT"),
    
    /**
     * A {@link ConvolutionalLayer}.
     */
    CONVOLUTIONAL("CONVOLUTIONAL"),
    
    /**
     * A {@link MaxPoolingLayer}.
     */
    MAXPOOLING("MAXPOOLING"),
    
    /**
     * A {@link FullyConnectedLayer}.
     */
    FULLY_CONNECTED("FULLY_CONNECTED"),
    
    /**
     * An {@link OutputLayer} or {@link SoftmaxOutputLayer}.
     */
    OUTPUT("OUTPUT");

    private final String name;

    private LayerType(String s) {
        name = s;
    }

    /**
     * Returns whether {@code otherName} is the name of this type. The
     * comparison is case-sensitive.
     *
     * @param otherName the name to compare, such as {@code "OUTPUT"}
     * @return {@code true} if the names are equal
     */
    public boolean equalsName(String otherName) {
        return name.equals(otherName);
    }

    /**
     * Returns the name of this type, which is the same as the constant's name.
     *
     * @return the name of this type, such as {@code "OUTPUT"}
     */
    @Override
    public String toString() {
        return this.name;
    }

}
