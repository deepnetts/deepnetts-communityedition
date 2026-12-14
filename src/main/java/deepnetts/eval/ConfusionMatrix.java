package deepnetts.eval;

/**
 * A <a href="https://www.deepnetts.com/cookbook/glossary/#confusion-matrix">confusion matrix</a>: how many test
 * examples of each actual class were predicted as each class. Rows are
 * the actual classes, columns the predicted ones, so the diagonal holds
 * the correct predictions.
 *
 * <p>For two classes, index 0 is negative and index 1 positive:
 * <pre>
 *                  predicted 0   predicted 1
 *    actual 0         TN            FP
 *    actual 1         FN            TP
 * </pre>
 *
 * <p>{@link ClassifierEvaluator} creates and fills the matrix. For more
 * than two classes it adds a first class {@code none}, which stays empty.
 *
 * @since 4.0.0
 */
public class ConfusionMatrix {
/*
 * TODO: linkovi na deep netts za ojasnjanje terninlogije
 * http://www.dataschool.io/simple-guide-to-confusion-matrix-terminology/
 * http://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html#sklearn.metrics.confusion_matrix   
 * https://www.analyticsvidhya.com/blog/2021/06/confusion-matrix-for-multi-class-classification/
 */
    
    /**
     * Class labels.
     */
    private final String[] classLabels;

    /**
     * Values in confusion matrix.
     */
    private final int[][] values;

    /**
     * Number of classes.
     */
    private final int classCount;

    /**
     * Total number of items classified in this matrix.
     * Sum of all matrix values
     */
    private int totalItems = 0;

    /**
     * Default setting for formating toString
     */
    private static final int STRING_DEFAULT_WIDTH = 7;

    /**
     * Creates an empty matrix for the given classes.
     *
     * @param classLabels the class names, in index order; the array is
     *        stored, not copied
     * @throws IllegalArgumentException if {@code classLabels} is
     *         {@code null}, has fewer than 2 names, or a name is
     *         {@code null} or empty
     */
    public ConfusionMatrix(String[] classLabels) {

        if (classLabels == null) throw new IllegalArgumentException("Class labels cannot be null!");

        if (classLabels.length < 2) throw new IllegalArgumentException("Class labels cannot be less then 2!");

        for(String label : classLabels)
            if ((label == null) || label.isEmpty()) throw new IllegalArgumentException("Class label cannot be null or empty String!");

        this.classLabels = classLabels;
        classCount = classLabels.length;
        this.values = new int[classCount][classCount]; // what about negative? must be included in class labels
    }

    /**
     * Returns how many examples of one actual class were predicted as one
     * class.
     *
     * @param actualIdx the actual class (row)
     * @param predictedIdx the predicted class (column)
     * @return the count
     */
    public final int get(final int actualIdx, final int predictedIdx) {
       return values[actualIdx][predictedIdx];
    }

    /**
     * Adds one example to the count at the given cell.
     *
     * @param actualIdx the actual class (row)
     * @param predictedIdx the predicted class (column)
     */
    public final void inc(final int actualIdx, final int predictedIdx) {
        values[actualIdx][predictedIdx]++;
        totalItems++; 
    }

    /**
     * Returns the number of classes.
     *
     * @return the number of rows (and columns)
     */
    public final int getClassCount() {
        return classCount;
    }

    @Override
    public String toString() {
        StringBuilder builder = new StringBuilder();

        int maxColumnWidth = STRING_DEFAULT_WIDTH;
        for (String label : classLabels)
            maxColumnWidth = Math.max(maxColumnWidth, label.length());

        maxColumnWidth+=2;
        
        builder.append("Confusion Matrix [actual, predicted]\n");
        // append column names
        builder.append(String.format("%1$" + maxColumnWidth + "s", "")).append(" |");
        for (String label : classLabels)
            builder.append(String.format("%1$" + maxColumnWidth + "s", label)).append(" |");
        builder.append("\n");
        // classLabels.length * maxColumnWidth  // none i actual
        
        // line
        for(int l=0; l< (classLabels.length+1) * (maxColumnWidth+2); l++)
            builder.append("-");

        builder.append("\n");
        
        for (int i = 0; i < values.length; i++) {
            builder.append(String.format("%1$" + maxColumnWidth + "s", classLabels[i])).append(" |");
            for (int j = 0; j < values[0].length; j++) {
                builder.append(String.format("%1$" + maxColumnWidth + "s", values[i][j])).append(" |");
            }
            builder.append("\n");

        }
        return builder.toString();
    }

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#true-positive">true positives</a> of a binary
     * classifier: the count at (1, 1).
     *
     * @return positive examples predicted as positive
     */
    public int getTruePositive() {
        return values[1][1];
    }


    /**
     * Returns the true positives of one class: the count on the diagonal.
     *
     * @param clsIdx the class
     * @return examples of the class predicted as the class
     */
    public int getTruePositive(int clsIdx) {
        return values[clsIdx][clsIdx];
    }

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#true-negative">true negatives</a> of a binary
     * classifier: the count at (0, 0).
     *
     * @return negative examples predicted as negative
     */
    public int getTrueNegative() {
        return values[0][0];
    }
    /*
    https://www.dataschool.io/simple-guide-to-confusion-matrix-terminology/
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
*/
    // saberi sva ostala polja, a izuzmi red i kolonu  za zadatu klasu
    // trebalo bi zapravo sabrati sva druga po dijagonali? kako racunati true neagtive za mulsti class classification a da ne dize tacnostt vestacki?
    // all non-ci instances that are not classified as c1 - sum everything just skip ci row and col
    /**
     * Meant to return the true negatives of one class.
     *
     * @param clsIdx the class
     * @return the count at (0, 0), whatever the class
     * @implNote Returns the count at (0, 0) for every class, instead of the
     *           examples that are neither actually nor predicted the class.
     *           In {@link ClassifierEvaluator}'s matrices that cell is the
     *           empty {@code none} class, so it is 0.
     */
    public int getTrueNegative(int clsIdx) {
        int trueNegative = 0;

//        for(int i = 0; i < classCount; i++) {
//            if (i == clsIdx) continue;
//            for(int j = 0; j < classCount; j++) {
//                if (j == clsIdx) continue;
//                trueNegative += values[i][j];
//            }
//        }
        trueNegative = values[0][0]; // negativni primeri
        return trueNegative;
    }

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#false-positive">false positives</a> of a
     * binary classifier: the count at (0, 1).
     *
     * @return negative examples predicted as positive
     */
    public int getFalsePositive() {
        return values[0][1];
    }

    // saberi celu clsIdx kolonu samo preskoci clsIdx red
    // all non-clsIdx that are classified/predicted as clsIdx
    /**
     * Returns the false positives of one class: its column without the
     * diagonal.
     *
     * @param clsIdx the class
     * @return examples of other classes predicted as the class
     */
    public int getFalsePositive(int clsIdx) {
        int falsePositive = 0;
        // ovo mi nije dobro za 1 npr!s?
        for(int i=0; i<classCount; i++) { // ukljuci i nultu/none klasu - one koji su predicted kao clasIdx a zapravo su none
            if (i == clsIdx) continue; // skip tp value at diagonal
            falsePositive += values[i][clsIdx];
        }

        return falsePositive;
    }

    // Doublechecked: 13.4.19.
    // saberi ceo red  u kome se nalazi zadati clsIdx. znaci clsIdx red a preskoci kolonu clsIdx
    // all clsIdx that are classified as non clasIdx
    /**
     * Returns the false negatives of one class: its row without the diagonal.
     *
     * @param clsIdx the class
     * @return examples of the class predicted as another class
     */
    public int getFalseNegative(int clsIdx) {
        int falseNegative = 0;

        for(int i=0; i<classCount; i++) {
            if (i == clsIdx) continue; // skip tp value at diagonal
            falseNegative += values[clsIdx][i]; // sum all cells in the clsIdx row
        }
        
        // oni koji su klasifikovani kao none a actualy su druge klase su takodje false negative! 
        // on ih zapravo i dodaje jer krece od nule

        return falseNegative;
    }

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#false-negative">false negatives</a> of a
     * binary classifier: the count at (1, 0).
     *
     * @return positive examples predicted as negative
     */
    public int getFalseNegative() {
        return values[1][0];
    }

    /**
     * Returns the class names.
     *
     * @return the stored array (not a copy)
     */
    public final String[] getClassLabels() {
        return classLabels;
    }

    /**
     * Returns the number of examples counted: the sum of all cells.
     *
     * @return the total count
     */
    public int getTotalItems() {
        return totalItems;
    }

    /**
     * The key under which {@link ClassificationMetrics} stores the true
     * positives.
     */
    public static final String TRUE_POSITIVE="TruePositive";
    
    /**
     * The key under which {@link ClassificationMetrics} stores the true
     * negatives.
     */
    public static final String TRUE_NEGATIVE="TrueNegative";
    
    /**
     * The key under which {@link ClassificationMetrics} stores the false
     * positives.
     */
    public static final String FALSE_POSITIVE="FalsePositive";
    
    
    /**
     * The key under which {@link ClassificationMetrics} stores the false
     * negatives.
     */
    public static final String FALSE_NEGATIVE="FalseNegative";

}