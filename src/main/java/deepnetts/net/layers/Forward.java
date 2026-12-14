package deepnetts.net.layers;

/**
 * A forward-pass computation. Layers keep one as an exchangeable
 * implementation of {@link Layer#forward()}, chosen when the layer is
 * initialized, for example single-threaded or multithreaded.
 *
 * @since 4.0.0
 */
@FunctionalInterface
public interface Forward {
    /**
     * Computes the outputs of the layer.
     */
    public void forward();
}
