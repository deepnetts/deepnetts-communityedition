package deepnetts.automl;

/**
 * A range of numbers to try for one hyperparameter: min, min + step,
 * ... up to max.
 *
 * <pre>{@code
 * search.paramRange(Parameters.LEARNING_RATE, Range.of(0.01f, 0.05f, 0.01f));
 * }</pre>
 *
 * @param <T> the type of the numbers, {@code Integer} or {@code Float}
 * @since 4.0.0
 */
public final class Range<T> {
    private final T min, max;
    private T step;
    private int randomNum; // if used for random sampling from given range
    private String strategy; // strategy to select specific values from the given range

    /**
     * Creates a range without a step.
     *
     * @param min the smallest value
     * @param max the largest value
     * @apiNote Add a step with {@link #step}; without one
     *          {@link HyperParameterSearch#paramRange} adds nothing.
     */
    public Range(T min, T max) {
        this.min = min;
        this.max = max;
    }
    
    /**
     * Creates a range.
     *
     * @param min the smallest value
     * @param max the largest value
     * @param step the distance between values
     */
    public Range(T min, T max, T step) {
        this.min = min;
        this.max = max;
        this.step = step;
    }    

    /**
     * Returns the smallest value.
     *
     * @return the smallest value
     */
    public T getMin() {
        return min;
    }

    /**
     * Returns the largest value.
     *
     * @return the largest value
     */
    public T getMax() {
        return max;
    }

    /**
     * Returns the step.
     *
     * @return the step, or {@code null} if not set
     */
    public T getStep() {
        return step;
    }
       
    /**
     * Creates a range without a step.
     *
     * @param <T> the type of the numbers
     * @param min the smallest value
     * @param max the largest value
     * @return the new range
     */
    public static <T> Range<T> of(T min, T max) {
        return new Range(min, max);
    }    
    
    /**
     * Creates a range.
     *
     * @param <T> the type of the numbers
     * @param min the smallest value
     * @param max the largest value
     * @param step the distance between values
     * @return the new range
     */
    public static <T> Range<T> of(T min, T max, T step) {
        return new Range(min, max).step(step);
    }      
    
    /**
     * Sets how many random values to draw from the range.
     *
     * @param randomNum the number of values
     * @return this range
     * @implNote Has no effect; the search uses every step.
     */
    public Range<T> randomNum(int randomNum) {    
        this.randomNum = randomNum;
        return this;
    }
    
    /**
     * Sets the distance between values.
     *
     * @param step the step; must be positive
     * @return this range
     */
    public Range<T> step(T step) {    
        this.step = step;
        return this;
    }    

    /**
     * Returns how many random values to draw.
     *
     * @return the number, 0 by default
     */
    public int getRandomNum() {
        return randomNum;
    }
    
    /**
     * Sets how values are chosen from the range.
     *
     * @param strategy the strategy name
     * @return this range
     * @implNote Has no effect; the search uses every step.
     */
    public Range<T> strategy(String strategy) {
        this.strategy = strategy;
        return this;        
    }

    /**
     * Returns the strategy name.
     *
     * @return the name, or {@code null} if not set
     */
    public String getStrategy() {
        return strategy;
    }
    
    
       
    
}
