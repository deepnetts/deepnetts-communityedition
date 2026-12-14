package deepnetts.data;

import deepnetts.util.RandomGenerator;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.TensorBase;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Random;
import javax.visrec.ml.data.DataSet;

/**
 * A data set of rows: each row has the same number of inputs and the same
 * number of target outputs.
 *
 * <pre>{@code
 * TabularDataSet<MLDataItem> data = new TabularDataSet<>(2, 1);
 * data.setColumnNames("x1", "x2", "y");
 * data.add(new DataSetItem(new float[] {0, 1}, new float[] {1}));
 * }</pre>
 *
 * <p>Column names matter for classification: the trainer and evaluator use
 * the names of the target columns as class names.
 *
 * @param <T> the type of the items
 * @see DataSets#readCsv(File, int, int, boolean, String)
 * @since 4.0.0
 */
public class TabularDataSet<T extends MLDataItem> extends javax.visrec.ml.data.BasicDataSet<T> {

    private int numInputs, numOutputs; // number of inputs and outputs / target values; omoguci zadavanje razlicitih kolona za ulaze i izlaze

    /**
     * The names of all columns, inputs first, then targets.
     */
    protected String[] columnNames; // column names - list of so I can add or remove columns - generate names, types from csv, If not recognized, treat as string or Object

    // TODO: do we need constructor with vector dimensions annd capacity?
    
    
    /**
     * Creates an empty data set with 0 inputs and 0 outputs, for subclasses.
     */
    protected TabularDataSet() {
        items = new ArrayList<>(); // lista elemenata koja sadrzi podatke. Da poubacujem objekte? ili nizoveprimitivne tipove. da imam columns, implementira novu verziju data seta        
    }

    /**
     * Creates an empty data set for rows with the given number of inputs and
     * outputs. The column names start as {@code null} values.
     *
     * @param numInputs the number of input columns
     * @param numOutputs the number of target columns
     */
    public TabularDataSet(int numInputs, int numOutputs) {
        this();
        this.numInputs = numInputs;
        this.numOutputs = numOutputs;
        this.columnNames = new String[numInputs+numOutputs];
    }

    /**
     * Returns the number of input columns.
     *
     * @return the number of inputs
     */
    public int getNumInputs() {
        return numInputs;
    }

    /**
     * Returns the number of target columns.
     *
     * @return the number of outputs
     */
    public int getNumOutputs() {
        return numOutputs;
    }

    /**
     * Shuffles this data set and splits it into the given number of parts of
     * about equal size, as used by cross-validation.
     *
     * <p>Each part's fraction is {@code 1 / parts} rounded to whole percent,
     * and then each part gets {@code (int) (size * fraction)} items.
     *
     * @param parts the number of parts; must be at least 1, otherwise the
     *        result is unspecified
     * @return the parts, which share their items with this data set
     * @throws IllegalArgumentException if the rounded fractions add up to
     *         more than 1, for example for 3 or 6 parts
     * @implNote Rounding to whole percent drops items for most part counts
     *           and makes 3 and 6 parts fail.
     */
    @Override
    public DataSet[] split(int parts) {
        double partSize = (Math.round((100d / parts)))/100d;
        double[] partsArr = new double[parts];
        for (int i = 0; i < parts; i++) {
            partsArr[i] = partSize;
        }

        return split(partsArr);
    }
    
    /**
     * Shuffles this data set and splits it into a training set and a test
     * set.
     *
     * <pre>{@code
     * TrainTestSplit split = data.trainTestSplit(0.8); // 80% for training
     * }</pre>
     *
     * @param splitRatio the fraction for the training set, between 0 and 1
     *        (exclusive); the test set gets the rest
     * @return the training and test sets, which share their items with this
     *         data set
     * @throws IllegalArgumentException if {@code splitRatio} is not between 0
     *         and 1
     * @see #split(double...)
     */
    public TrainTestSplit trainTestSplit(double splitRatio) {
        DataSet[] parts = this.split(splitRatio, 1-splitRatio); // kako obezbediti da u oba data seta bude podjednaka distribucija target varijable?
        return new TrainTestSplit(parts[0], parts[1]);        
    }

    /**
     * Shuffles this data set and splits it into parts of the given sizes.
     *
     * <p>Each part gets {@code (int) (size * fraction)} items, in order, from
     * the shuffled data set. Because every part is rounded down, a few items
     * may not be in any part: {@code split(0.8)} of 10 items gives 8 and 1.
     *
     * @param parts the fraction for each part, each greater than 0, adding
     *        up to at most 1; a single value {@code f} means the two parts
     *        {@code f} and {@code 1 - f}
     * @return the parts, which share their items with this data set
     * @throws IllegalArgumentException if no fraction is given, a fraction is
     *         0 or negative, or the fractions add up to more than 1
     * @apiNote The shuffle uses the default random generator, so the parts
     *          are the same on every run if its seed is set. This data set
     *          stays shuffled afterwards.
     */
    @Override
    public DataSet[] split(double... parts) {
        if (parts.length < 1) {
            throw new IllegalArgumentException("");
        } else if (parts.length == 1) {
            double[] newParts = new double[2];
            newParts[0] = parts[0];
            newParts[1] = 1 - parts[0];
            parts = newParts;
        }

        double partsSum = 0;
        for (int i = 0; i < parts.length; i++) {
            if (parts[i] <= 0) {
                throw new IllegalArgumentException("Value of the part cannot be zero or negative!");
            }
            partsSum += parts[i];
        }

        if (partsSum > 1) { // a sta ako je int?
            throw new IllegalArgumentException("Sum of parts cannot be larger than 1!");
        }

        DataSet[] subSets = new TabularDataSet[parts.length];
        int itemIdx = 0;

        this.shuffle(); // shuffle before splting, using global random seed - should be configurable
        for (int p = 0; p < parts.length; p++) {
            TabularDataSet subSet = new TabularDataSet(this.numInputs, this.numOutputs);
            subSet.setColumnNames(this.columnNames);
            int itemsCount = (int) (size() * parts[p]);

            for (int j = 0; j < itemsCount; j++) {
                subSet.add(items.get(itemIdx));
                itemIdx++;
            }

            subSets[p] = subSet;
        }

        return subSets;
    }

    /**
     * Shuffles the items in place, using the default random generator.
     *
     * @see deepnetts.util.RandomGenerator#getDefault()
     */
    @Override
    public void shuffle() {
        Random rnd = RandomGenerator.getDefault().getRandom();
        Collections.shuffle(items, rnd);
    }

    /**
     * Shuffles the items in place, using a new random generator with the
     * given seed. The same seed gives the same order.
     *
     * @param seed the seed for the random generator
     */
    public void shuffle(int seed) {
        Random rnd = new Random(seed);
        Collections.shuffle(items, rnd);
    }

    /**
     * Returns the names of all columns, inputs first, then targets.
     *
     * @return the stored array (not a copy), or {@code null} values if no
     *         names were set
     */
    @Override
    public String[] getColumnNames() {
        return columnNames;
    }

    /**
     * Sets the names of all columns, inputs first, then targets. The array is
     * stored, not copied.
     *
     * @param columnNames one name per column
     */
    @Override
    public void setColumnNames(String... columnNames) {
        this.columnNames = columnNames;
    }

    /**
     * Returns the names of the target columns: the names after the first
     * {@link #getNumInputs()} names.
     *
     * @return a new array of {@link #getNumOutputs()} names; an entry is
     *         {@code null} if no name was set
     */
    @Override
    public String[] getTargetColumnsNames() {
        String[] targetLabels = new String[numOutputs];
        for (int i = 0; i < numOutputs; i++) {
            targetLabels[i] = columnNames[numInputs + i];
        }

        return targetLabels;
    }
/*
    public boolean hasMissingValues(String colName) {
        boolean hasMissing = false;
        
        
        return hasMissing;        
    }
  */  
    float values[][];   // TODO: put values from list into this matrix
    // todo: return how many missing values it has
    /**
     * Checks a column for missing ({@code NaN}) values.
     *
     * @param colIdx the column index
     * @return {@code true} if the column has a missing value
     * @implNote Not working yet: the values are never copied into the table
     *           this method reads, so every call throws
     *           {@code NullPointerException}.
     */
    public boolean hasMissingValues(int colIdx) {
        for(int rowIdx=0; rowIdx < values.length; rowIdx++) {
            if ( Float.isNaN(values[rowIdx][colIdx])) return true;
        }
        
        return false;        
    }
    
    // fo all cols
    /**
     * Checks every column for missing ({@code NaN}) values.
     *
     * @return one flag per column
     * @implNote Not working yet; see {@link #hasMissingValues(int)}.
     */
    public boolean[] hasMissingValues() {
        boolean[] hasMissing=new boolean[numInputs + numOutputs];
        
        for(int colIdx=0; colIdx < numInputs + numOutputs; colIdx++) {
            hasMissing[colIdx] = hasMissingValues(colIdx);
        }
                
        return hasMissing;        
    }    

    /**
     * Counts the missing ({@code NaN}) values in a column.
     *
     * @param colIdx the column index
     * @return the number of missing values
     * @implNote Not working yet; see {@link #hasMissingValues(int)}.
     */
    public int countMissingValues(int colIdx) {
        int count = 0;
        
        for(int rowIdx=0; rowIdx < values.length; rowIdx++) {
            if ( Float.isNaN(values[rowIdx][colIdx])) count++;
        }
                    
        return count;
    }
    
    /**
     * Counts the missing ({@code NaN}) values in every column.
     *
     * @return one count per column
     * @implNote Not working yet; see {@link #hasMissingValues(int)}.
     */
    public int[] countMissingValues() {
        int[] count = new int[numInputs+numOutputs];
        
        for(int colIdx=0; colIdx < numInputs+numOutputs; colIdx++) {
           count[colIdx] = countMissingValues(colIdx);
        }
                    
        return count;
    }    
    
    // desc stats for all columns: min, max, mean, median, q1, q3, iqr
    //  hasOutliers countOutliers   > q3+1.5*iqr
    
    
    
//    public DataSetStats descStat() {
//        //Tensor min, max, std, mean;
//        DataSetStats inputStats = new DataSetStats(items.get(0).getInput());
//        DataSetStats targetStats = new DataSetStats(items.get(0).getTargetOutput());
//        
//        for(MLDataItem item : items) {
//            inputStats.add(item.getInput());
//            targetStats.add(item.getTargetOutput());                        
//        }
//        
//        return inputStats;
//    }
       
}