package deepnetts.util;

import deepnetts.data.DataSetItem;
import deepnetts.data.TabularDataSet;
import java.util.Arrays;

/**
 * Static statistics functions for {@code float} arrays.
 *
 * <pre>{@code
 * Stats s = Statistics.descriptiveStatistics(new float[] {4, 1, 3, 2});
 * s.getMean();     // 2.5
 * s.getMedian();   // 2.5
 * s.getVar();      // 1.25 (population variance)
 * }</pre>
 *
 * <p>Arrays must not be empty; otherwise the result is unspecified.
 *
 * @implNote {@link #descriptiveStatistics} divides by n, while
 *           {@link #variance} and {@link #standardDeviation} divide by
 *           n &minus; 1, so the two give different values for the same data.
 * @since 4.0.0
 */
public class Statistics {
        
    /* 
     * da i meod za correlation matrix
     * da radi nad listom nizom i data setom
     * ubaciti proveru normalosti tipa wilcox i DETEKCIJU OUTLIERA (da li ima vrednosti van IQR )_
     */
        
    /**
     * Counts the values in equal-width bins from min(0, smallest value) to
     * the largest value.
     *
     * @param values the values
     * @param numBins the number of bins; must be positive
     * @return the histogram
     * @apiNote When all values are positive the bins start at 0, not at the
     *          smallest value, so the first bins can be empty.
     */
    public static Histogram histogram(final float[] values, int numBins) {
        float[] sortedValues = new float[values.length];        
        System.arraycopy(values, 0, sortedValues, 0, values.length);
        Arrays.sort(sortedValues);        

        int[] bins = new int[numBins];
        
        float min = sortedValues[0];
        if (min>0) min=0;
        float max = sortedValues[sortedValues.length-1];
        float range = max - min;
        float binWidth = range / numBins;
            
        int binIdx;
        for(int i=0; i<sortedValues.length; i++) {      
            binIdx = (int)( Math.abs(sortedValues[i] - min) / binWidth);     
            if (binIdx > bins.length-1) binIdx = bins.length-1;
            bins[binIdx]++;
        }
        
        Histogram hist = new Histogram();
        hist.setBins(bins);
        hist.setBinWidth(binWidth);
        hist.setNumBins(numBins);
        
        return hist;
    }
    
    /**
     * Counts the values in equal-width bins from {@code min} to
     * {@code max}. Values at or above the last bin go into the last bin.
     *
     * @param values the values; should lie between {@code min} and
     *        {@code max}, otherwise the result is unspecified
     * @param numBins the number of bins; must be positive
     * @param min the start of the first bin
     * @param max the end of the last bin
     * @return the histogram
     */
    public static Histogram histogram(final float[] values, int numBins, float min, float max) {
        float[] sortedValues = new float[values.length];        
        System.arraycopy(values, 0, sortedValues, 0, values.length);
        Arrays.sort(sortedValues);        

        int[] bins = new int[numBins];
        
        float range = max - min;
        float binWidth = range / numBins;
            
        int binIdx;
        for(int i=0; i<sortedValues.length; i++) {      
            binIdx = (int)( Math.abs(sortedValues[i] - min) / binWidth);     
            if (binIdx > bins.length-1) binIdx = bins.length-1; // TODO; doublecheck
            bins[binIdx]++;
        }
        
        Histogram hist = new Histogram();
        hist.setBins(bins);
        hist.setBinWidth(binWidth);
        hist.setNumBins(numBins);
        
        return hist;
    }    
    
    /**
     * Counts the values in &radic;n equal-width bins from the smallest to
     * the largest value.
     *
     * @param values the values; at least 1
     * @return the histogram
     */
    public static Histogram histogram(final float[] values) {    
        Stats stats = descriptiveStatistics(values);
        int numBins = (int)Math.sqrt(stats.count());
        return histogram(values, numBins, stats.getMin(), stats.getMax());
    }
    
    /**
     * Counts of values per bin.
     */
    public static class Histogram {
        private int[] bins;
        private float binWidth;
        private int numBins;

        /**
         * Returns the count in each bin.
         *
         * @return the live array of counts
         */
        public int[] bins() {
            return bins;
        }

        /**
         * Returns the width of one bin.
         *
         * @return the width of one bin
         */
        public float binWidth() {
            return binWidth;
        }

        /**
         * Returns the number of bins.
         *
         * @return the number of bins
         */
        public int numBins() {
            return numBins;
        }

        /**
         * Sets the counts.
         *
         * @param bins the counts
         */
        public void setBins(int[] bins) {
            this.bins = bins;
        }

        /**
         * Sets the width of one bin.
         *
         * @param binWidth the width of one bin
         */
        public void setBinWidth(float binWidth) {
            this.binWidth = binWidth;
        }

        /**
         * Sets the number of bins.
         *
         * @param numBins the number of bins
         */
        public void setNumBins(int numBins) {
            this.numBins = numBins;
        }
            
    }
    
//    public static Map<Column, DescriptiveStatistics> descriptiveStatistics(final DataSet<MLDataItem> values) {    
//        values.getItems().get(0).getInput();
//        // tensor je prosto niz: uraditi statistiku za niz nizova
//        return null;
//    }
    
//    public static DescriptiveStatistics descriptiveStatistics(final List<Float> values) {
//        float[] arrValues = values.toArray(new Float[values.size()]);
//        return descriptiveStatistics(arrValues);
//    }    
    
    /**
     * Returns count, min, max, mean, median, variance, standard deviation
     * and quartiles of the values.
     *
     * <p>Variance and standard deviation are population values (divided by
     * n). Q1 and Q3 are the sorted values at index n/4 and 3n/4, without
     * interpolation.
     *
     * @param values the values; not changed
     * @return the statistics
     * @throws ArrayIndexOutOfBoundsException if {@code values} is empty
     */
    public static Stats descriptiveStatistics(final float[] values) {
        Stats stats = new Stats();
        float min, max, mean, std, variance, median, q1,q3;
        min = values[0];
        max = values[0];
        mean = 0;
        variance=0;
              
        // calculate min, max and mean in one loop / pass
        for (int i = 0; i < values.length; i++) {
            if (values[i] < min) {
                min = values[i];
            }
            
            if (values[i] > max) {
                max = values[i];
            }            
            
            mean += values[i];
        }      
        
        mean = mean / values.length;
        
        stats.setMin(min);
        stats.setMax(max);
        stats.setMean(mean);        

        for (int i = 0; i < values.length; i++) {
            variance += Math.pow(values[i]-mean, 2);            
        }
        
        variance = variance/values.length;             
        std = (float)Math.sqrt(variance);
        
        stats.setVar(variance);
        stats.setStd(std);
        
        float[] sortedValues = new float[values.length];
        
        // median
        System.arraycopy(values, 0, sortedValues, 0, values.length);
        Arrays.sort(sortedValues);
                
        if (sortedValues.length % 2 != 0) {
            median = sortedValues[(sortedValues.length / 2)];
        } else {
            median = (sortedValues[(sortedValues.length / 2)-1] + sortedValues[(sortedValues.length / 2)]) / 2.0f;
        }

        stats.setMedian(median);
        
        // q1 q3
        int q1Idx = (int)(sortedValues.length * 0.25);
        int q3Idx = (int)(sortedValues.length * 0.75);

        stats.setQ1(sortedValues[q1Idx]);
        stats.setQ3(sortedValues[q3Idx]);
        stats.setCount(values.length);
                
        return stats;
    }
    
    
    /**
     * Returns the largest value.
     *
     * @param values the values
     * @return the largest value
     */
    public static float max(final float[] values) {
        float max = values[0];
        for (int i = 1; i < values.length; i++) {
            if (values[i] > max) {
                max = values[i];
            }
        }
        return max;
    }

    /**
     * Returns the smallest value.
     *
     * @param values the values
     * @return the smallest value
     */
    public static float min(final float[] values) {
        float min = values[0];
        for (int i = 1; i < values.length; i++) {
            if (values[i] < min) {
                min = values[i];
            }            
        }
        return min;
    }
    
    /**
     * Returns the smallest and the largest value.
     *
     * @param values the values
     * @return the range
     */
    public static Range range(final float values[]) {
        float min = values[0];
        float max = values[0];
        for (int i = 1; i < values.length; i++) {
            if (values[i] < min) {
                min = values[i];
            } else if (values[i] > max) {
                max = values[i];
            }
        }
        return Range.of(min, max);
    }

    /**
     * Returns the mean.
     *
     * @param values the values
     * @return the mean
     */
    public static float mean(final float[] values) {
        float mean = 0;
        for (int i = 0; i < values.length; i++) {
            mean += values[i];
        }
        mean = mean / values.length;
        return mean;
    }    
    
    /**
     * Returns the sample standard deviation (divided by n &minus; 1).
     *
     * @param values the values; at least 2
     * @param mean the mean of the values
     * @return the standard deviation
     */
    public static float standardDeviation(final float[] values, final float mean) {
        float variance = 0;
        for (int i = 0; i < values.length; i++) {
            variance += Math.pow(values[i]-mean, 2);
        }
        final float std = (float)Math.sqrt(variance/(values.length-1));
        return std;
    }
    
    /**
     * Returns the sample variance (divided by n &minus; 1).
     *
     * @param values the values; at least 2
     * @param mean the mean of the values
     * @return the variance
     */
    public static float variance(final float[] values, final float mean) {
        float variance = 0;
        for (int i = 0; i < values.length; i++) {
            variance += Math.pow(values[i]-mean, 2);
        }
        variance = variance/(values.length-1);
        return variance;
    }    
    
    /**
     * Returns the Pearson correlation coefficient of two arrays, from
     * &minus;1 to 1.
     *
     * @param values1 the first values
     * @param values2 the second values
     * @return the coefficient; {@code NaN} if either array is constant
     * @throws IllegalArgumentException if the arrays differ in length
     */
    public static float correlation(float[] values1, float[] values2) {
        // can itbe performed over arrays of difefrent size? da li postoji ovaj uslov? radi se o karakteristikama istih tacaka
        if (values1.length != values2.length) throw new IllegalArgumentException("Arrays are not of the same size!");
                
        float r, numeratorSum=0, denominatorSum1=0, denominatorSum2=0;
        float mean1 = 0;
        float mean2 = 0;
        
        // calculate means for both arrays
        for (int i = 0; i < values1.length; i++) {
            mean1 += values1[i];
            mean2 += values2[i];
        }        
        mean1 = mean1 / values1.length;
        mean2 = mean2 / values2.length;
        
        // calculate numerator and denominator sums
        for (int i = 0; i < values1.length; i++) {
            numeratorSum += (values1[i]-mean1) * (values2[i]-mean2);
            denominatorSum1 += Math.pow(values1[i]-mean1, 2);
            denominatorSum2 += Math.pow(values2[i]-mean2, 2);
        }
        
        r = numeratorSum / (float)Math.sqrt(denominatorSum1 * denominatorSum2);
        
        return r;
    }
    
    // correlationMatrix - correlation for all posible cominations of the given attributes
    // shoul dreturn correlation matrix
    /**
     * Returns the correlation of every pair of rows.
     *
     * @param values one row per variable; rows must have equal length
     * @return a square matrix with 1 on the diagonal
     */
    public static float[][] correlationMatrix(final float[][] values) {
        // pretpostavka je da su obe dimenzije iste, ipak proveri
        // zasto je ulaz matrica, mozda da bude data set?
        float[][] correlationMatrix = new float[values.length][values.length];
        
        // pretpostavka je da ej simetricna smanji broj izracunavanja - na dijagonali su 1
        for(int i=0; i<values.length; i++) {
            for(int j=0; j<values.length; j++) {
                correlationMatrix[i][j] = correlation(values[i], values[j]);
            }
        }
        
        return correlationMatrix;
    }
    
    /**
     * Returns the number of {@code NaN} values.
     *
     * @param values the values
     * @return the count
     * @implNote Always returns 0, because {@code x == Float.NaN} is never
     *           true; use {@code Float.isNaN(x)}.
     */
    public static int missingValuesCount(final float[] values) {
        int nanCount = 0;
        
        for(int i=0; i<values.length; i++) {
            if (values[i] == Float.NaN) nanCount++;
        }
        
        return nanCount;
    }

    /**
     * Returns the number of {@code NaN} values in each column.
     *
     * @param values the rows
     * @return one count per column
     * @implNote Always returns zeros, and loops over the
     *           number of rows instead of columns, so it throws
     *           {@code ArrayIndexOutOfBoundsException} when there are more rows
     *           than columns.
     */
    public static int[] missingValuesCount(final float[][] values) {
        int[] nanCount = new int[values[0].length];
        
        for(int r=0; r<values.length; r++) {
            for(int c=0; c<values.length; c++) {
                if (values[r][c] == Float.NaN) nanCount[c]++;
            }
        }
        
        return nanCount;
    }
    
    /**
     * Returns the number of {@code NaN} values in each column of a data
     * set, inputs first, then targets.
     *
     * @param dataSet the data set; must have column names
     * @return one count per column
     * @implNote Always returns zeros.
     */
    public static int[] missingValuesCount(TabularDataSet<DataSetItem> dataSet) {
        int[] nanCount = new int[dataSet.getColumnNames().length]; // getColumns().size()
        
        for(DataSetItem item : dataSet) {
            final float[] inputs = item.getInput().getValues();            
            for(int c=0; c<inputs.length; c++) {
                if (inputs[c] == Float.NaN) nanCount[c]++;
            }
            
            float[] outputs = item.getTargetOutput().getValues();            
            for(int c=0; c<outputs.length; c++) {
                if (outputs[c] == Float.NaN) nanCount[inputs.length+c]++;
            }                        
        }
        
        return nanCount;
    }    
    
    // todo: contingency table: relationship between category and frequency of values
    
    //Shapiro-Wilk Test 
    // https://en.wikipedia.org/wiki/Shapiro%E2%80%93Wilk_test
    // https://www.epa.gov/sites/production/files/2015-10/documents/monitoring_appendd_1997.pdf
//    public static float checkNormalDistribution() {
//        return 0;
//    }
    
}