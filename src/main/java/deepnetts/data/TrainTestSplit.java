package deepnetts.data;

import javax.visrec.ml.data.DataSet;

/**
 * The two parts of a data set split for training and testing: the
 * <a href="https://www.deepnetts.com/cookbook/glossary/#training-set">training set</a> the model learns from, and
 * the <a href="https://www.deepnetts.com/cookbook/glossary/#test-set">test set</a> that shows how well it does on
 * examples it has not seen.
 *
 * <p>Create one with {@link TabularDataSet#trainTestSplit(double)} or
 * {@link DataSets#trainTestSplit(DataSet, double)}.
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#traintest-split">Glossary: train/test split</a>
 * @since 4.0.0
 */
public final class TrainTestSplit {
    private final DataSet<MLDataItem> trainingSet, testSet;
    // todo:store only indexes of the underlying data set, not copies of the original data set
    // add info about how it was splited is it balanced etc.
    // ideja use: int streams za indekse , mada mogu i ovako liste, ubaci batches u igru
    // todo: TrainTestVal split
    // a kako bi bilo da ubacim u dat aset metodu dataSet.trainTestSplit(0.7) // to je uobicajna praksa
    // da za minimalno koriscenje api-ja mora da zna/razume 3 koncepta/klase (max 5)
  
    /**
     * Creates a pair from two data sets. The data sets are stored, not
     * copied.
     *
     * @param trainingSet the training set
     * @param testSet the test set
     */
    public TrainTestSplit(DataSet<MLDataItem> trainingSet, DataSet<MLDataItem> testSet) {
        this.trainingSet = trainingSet;
        this.testSet = testSet;
    }

    /**
     * Returns the training set.
     *
     * @return the training set
     */
    public DataSet<MLDataItem> getTrainingSet() {
        return trainingSet;
    }
    
    /**
     * Returns the test set.
     *
     * @return the test set
     */
    public DataSet<MLDataItem> getTestSet() {
        return testSet;
    }
    
}
