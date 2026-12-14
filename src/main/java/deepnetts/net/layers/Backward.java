package deepnetts.net.layers;

/**
 * A backward-pass computation. Layers keep one as an exchangeable
 * implementation of {@link Layer#backward()}, chosen when the layer is
 * initialized, for example single-threaded or multithreaded.
 *
 * @since 4.0.0
 */
@FunctionalInterface
public interface Backward {
    /**
     * Computes the errors and weight changes of the layer.
     */
    public void backward();
}
