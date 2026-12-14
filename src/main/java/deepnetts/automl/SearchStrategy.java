package deepnetts.automl;

/**
 * Strategies for choosing which combinations to train.
 *
 * @implNote Nothing uses this type yet; the search is always a grid
 *           search.
 * @since 4.0.0
 */
public enum SearchStrategy {
    /**
     * Train every combination.
     */
    GRID, 
    /**
     * Train randomly chosen combinations.
     */
    RANDOM,
    /**
     * Train many combinations briefly, then continue only the best.
     */
    HALVING;
}
