package deepnetts.util;

/**
 * The smallest and the largest of a set of numbers.
 *
 * @since 4.0.0
 */
public final class Range {
    private final float min, max;

    /**
     * Creates a range.
     *
     * @param min the smallest value
     * @param max the largest value
     */
    public Range(float min, float max) {
        this.min = min;
        this.max = max;
    }   
    
    /**
     * Returns the smallest value.
     *
     * @return the smallest value
     */
    public float min() {
        return min;
    }

    /**
     * Returns the largest value.
     *
     * @return the largest value
     */
    public float max() {
        return max;
    }
    
    /**
     * Creates a range.
     *
     * @param min the smallest value
     * @param max the largest value
     * @return the new range
     */
    public static Range of(float min, float max) {
        return new Range(min, max);
    }
    
}
