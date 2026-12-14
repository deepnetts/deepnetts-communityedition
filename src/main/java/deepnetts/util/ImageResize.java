package deepnetts.util;

    /**
     * How {@link deepnetts.data.ImageSet} fits images to its size:
     * {@code STRATCH} stretches them, which can distort them, and
     * {@code CENTER} scales them to fit and centers them on white.
     *
     * @see deepnetts.data.ImageSet#setResizeStrategy
     * @since 4.0.0
     */
    public enum ImageResize {
        STRATCH, CENTER;
    }