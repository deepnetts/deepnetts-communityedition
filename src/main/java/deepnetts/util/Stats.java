package deepnetts.util;

/**
 * Descriptive statistics of a set of numbers: count, min, max, mean,
 * median, standard deviation, variance and quartiles. Made by
 * {@link Statistics#descriptiveStatistics}.
 *
 * @since 4.0.0
 */
public final class Stats {
    private float min, max, mean, median, std, var, q1, q3;
    private int count;

    /**
     * Returns the smallest value.
     *
     * @return the smallest value
     */
    public float getMin() {
        return min;
    }

    /**
     * Sets the smallest value.
     *
     * @param min the smallest value
     */
    public void setMin(float min) {
        this.min = min;
    }

    /**
     * Returns the largest value.
     *
     * @return the largest value
     */
    public float getMax() {
        return max;
    }

    /**
     * Sets the largest value.
     *
     * @param max the largest value
     */
    public void setMax(float max) {
        this.max = max;
    }

    /**
     * Returns the mean.
     *
     * @return the mean
     */
    public float getMean() {
        return mean;
    }

    /**
     * Sets the mean.
     *
     * @param mean the mean
     */
    public void setMean(float mean) {
        this.mean = mean;
    }

    /**
     * Returns the median.
     *
     * @return the median
     */
    public float getMedian() {
        return median;
    }

    /**
     * Sets the median.
     *
     * @param median the median
     */
    public void setMedian(float median) {
        this.median = median;
    }

    /**
     * Returns the standard deviation.
     *
     * @return the standard deviation
     */
    public float getStd() {
        return std;
    }

    /**
     * Sets the standard deviation.
     *
     * @param std the standard deviation
     */
    public void setStd(float std) {
        this.std = std;
    }

    /**
     * Returns the variance.
     *
     * @return the variance
     */
    public float getVar() {
        return var;
    }

    /**
     * Sets the variance.
     *
     * @param var the variance
     */
    public void setVar(float var) {
        this.var = var;
    }

    /**
     * Returns the first quartile.
     *
     * @return the first quartile
     */
    public float getQ1() {
        return q1;
    }

    /**
     * Sets the first quartile.
     *
     * @param q1 the first quartile
     */
    public void setQ1(float q1) {
        this.q1 = q1;
    }

    /**
     * Returns the third quartile.
     *
     * @return the third quartile
     */
    public float getQ3() {
        return q3;
    }

    /**
     * Sets the third quartile.
     *
     * @param q3 the third quartile
     */
    public void setQ3(float q3) {
        this.q3 = q3;
    }

    /**
     * Returns the interquartile range, Q3 minus Q1.
     *
     * @return the interquartile range
     */
    public float getIqr() {
        return q3 - q1;
    }
    
    /**
     * Returns max minus min.
     *
     * @return the range
     */
    public float getRange() {
        return max - min;
    }

    /**
     * Returns the number of values.
     *
     * @return the number of values
     */
    public int count() {
        return count;
    }

    /**
     * Sets the number of values.
     *
     * @param count the number of values
     */
    public void setCount(int count) {
        this.count = count;
    }

    

    @Override
    public String toString() {
        return "Count=" + count + System.lineSeparator() +
                "Min=" + min + ", Max=" + max +", Range=" + getRange() + System.lineSeparator() +
                "Mean=" + mean + ", Median=" + median + System.lineSeparator() +
                "Std=" + std + ", Var=" + var + System.lineSeparator() +
                "Q1=" + q1 + ", Q3=" + q3 + ", IQR=" + getIqr();
    }

    
    
}
