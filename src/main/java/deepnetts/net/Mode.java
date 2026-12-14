package deepnetts.net;

/**
 * What a network is doing right now, which changes how some layers
 * compute.
 *
 * <p>The trainer sets {@link #TRAIN} when training starts and
 * {@link #INFERENCE} when it ends; you normally never set it yourself.
 *
 * @see NeuralNetwork#setMode(Mode)
 * @since 4.0.0
 */
public enum Mode {
    /**
     * Training. Layers with dropout drop outputs only in this mode.
     */
    TRAIN,
    /**
     * Making predictions, the default. Dropout is off.
     */
    INFERENCE,
    /**
     * Not used.
     */
    DEBUG;
}

