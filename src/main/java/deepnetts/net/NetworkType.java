package deepnetts.net;

/**
 * The kinds of neural network. Each layer stores the kind of network it
 * belongs to, and a network saved as JSON stores it too.
 *
 * @see NeuralNetwork
 * @since 4.0.0
 */
public enum NetworkType {
    /**
     * A {@link FeedForwardNetwork}.
     */
    FEEDFORWARD("FEEDFORWARD"),
    /**
     * A {@link ConvolutionalNetwork}.
     */
    CONVOLUTIONAL("CONVOLUTIONAL"),
    /**
     * Reserved; no network class uses it.
     */
    FEEDFORWARDLM("FEEDFORWARDLM"),
    /**
     * A {@link CBOWNetwork}.
     */
    CBOW("CBOW"),
    /**
     * A {@link SkipGramNetwork}.
     */
    SKIPGRAM("SKIPGRAM");
    
    private final String name;       

    private NetworkType(String s) {
        name = s;
    }    
    
    /**
     * Returns whether the given string is the name of this type.
     *
     * @param otherName the string to compare, such as {@code "CONVOLUTIONAL"}
     * @return {@code true} if it equals this type's name
     */
    public boolean equalsName(String otherName) {
        return name.equals(otherName);
    }
    
    /**
     * Returns the type of the given network class.
     *
     * @param networkClass a network class, such as
     *        {@code FeedForwardNetwork.class}
     * @return the matching type
     * @throws RuntimeException if the class is not one of the four network
     *         classes in this package
     */
    public static NetworkType Of(Class networkClass) {
        if (networkClass.equals(FeedForwardNetwork.class)) {
            return FEEDFORWARD;
        } else if (networkClass.equals(ConvolutionalNetwork.class)){
            return CONVOLUTIONAL;
        } else if (networkClass.equals(CBOWNetwork.class)) {
            return CBOW;
        } else if (networkClass.equals(SkipGramNetwork.class)) {
            return SKIPGRAM;
        }

       throw new RuntimeException("Unknown network type!");       
    }

    /**
     * Returns the name of this type, the same as {@link #name()}.
     *
     * @return the name of this type
     */
    @Override
    public String toString() {
       return this.name;
    }        
}
