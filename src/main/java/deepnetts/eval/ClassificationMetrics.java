package deepnetts.eval;

import static java.lang.Math.sqrt;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import javax.visrec.ml.eval.EvaluationMetrics;

/**
 * Classification metrics, computed from four counts: true positives (TP),
 * true negatives (TN), false positives (FP) and false negatives (FN).
 *
 * <pre>{@code
 * ClassificationMetrics m = new ClassificationMetrics(3, 1, 1, 5); // TN FP FN TP
 * m.getAccuracy();  // 0.8   = (TP + TN) / total
 * m.getPrecision(); // 0.833 = TP / (TP + FP)
 * m.getRecall();    // 0.833 = TP / (TP + FN)
 * }</pre>
 *
 * <p>The getters compute each value from the counts. The inherited
 * {@link #get(String)} returns only the values the creator stored with
 * {@link #set(String, float)}; {@link ClassifierEvaluator} stores the
 * four counts and {@code ACCURACY}, {@code PRECISION}, {@code RECALL} and
 * {@code F1SCORE}. For another key, {@code get} throws
 * {@code NullPointerException}.
 *
 * <p>A metric whose denominator is 0 is {@code NaN}, except where a
 * method says otherwise.
 *
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#accuracy">Glossary: accuracy</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#precision">Glossary: precision</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#recall">Glossary: recall</a>
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#f1-score">Glossary: F1 score</a>
 * @since 4.0.0
 */
public final class ClassificationMetrics extends EvaluationMetrics {

//  * https://www.dataschool.io/simple-guide-to-confusion-matrix-terminology/
    // todo: add Cohen's Kappa and others from the above link, 
    // also balanced accuracy
    
    private String classLabel;    
    
    private final float truePositive;
    private final float trueNegative;
    private final float falsePositive;
    private final float falseNegative;
    private final float total;
    
    private ConfusionMatrix confusionMatrix;
    private int classIdx;
    
    private static final HashMap<String, String> descriptions;
    
    static {
        descriptions = new HashMap<>();
        descriptions.put(ACCURACY, "How often is a classifier correct in total (percent of correct classifications)");
        descriptions.put(PRECISION, "How often is a classifier correct when it gives positive prediction");
        descriptions.put(RECALL, "When it is actually positive class, how often does it give positive prediction");
        descriptions.put("Specificity", "When it is actually negative class, how often does it give negative prediction");
        descriptions.put("FalsePositiveRate", "How often it gives false positive prediction in total (percent of false positive predictions)");
        descriptions.put("FalseNegativeRate", "How often it gives false negative prediction in total (percent of false negative predictions)");
        descriptions.put(F1SCORE, "Harmonic average (balance) of precision and recall");
        descriptions.put(ConfusionMatrix.TRUE_POSITIVE , "Number of examples correctly classified as positive");
        descriptions.put(ConfusionMatrix.TRUE_NEGATIVE, "Number of examples correctly classified as negative");
        descriptions.put(ConfusionMatrix.FALSE_POSITIVE, "Number of examples incorrectly classified as positive");
        descriptions.put(ConfusionMatrix.FALSE_NEGATIVE, "Number of examples incorrectly classified as negative");
    }    
         
    /**
     * Creates the metrics of a binary classifier from its confusion matrix,
     * and stores the counts and the totals of correct and incorrect
     * predictions.
     *
     * @param confMatrix a two-class matrix
     */
    public ClassificationMetrics(ConfusionMatrix confMatrix) {
        this.confusionMatrix = confMatrix;
        
        // kada se instancira za multi class treba da sabira dijagonalu
        this.truePositive = confMatrix.getTruePositive();
        this.trueNegative = confMatrix.getTrueNegative();
        this.falsePositive = confMatrix.getFalsePositive();
        this.falseNegative = confMatrix.getFalseNegative();
        this.total = falseNegative + falsePositive + trueNegative + truePositive;
        
        this.set(ConfusionMatrix.TRUE_POSITIVE, truePositive);
        this.set(ConfusionMatrix.TRUE_NEGATIVE, trueNegative);
        this.set(ConfusionMatrix.FALSE_POSITIVE, falsePositive);
        this.set(ConfusionMatrix.FALSE_NEGATIVE, falseNegative);  
        
        this.set("TotalCorrect", truePositive + trueNegative);
        this.set("TotalIncorrect", falsePositive + falseNegative);        
        
    }
    
    /**
     * Creates the metrics of one class of a multiclass confusion matrix,
     * treating that class as positive and the others as negative.
     *
     * @param confMatrix the matrix
     * @param classLabel the class name
     * @param classIdx the class index in the matrix
     * @implNote TN is taken from cell (0, 0) for every class,
     *           so {@link #getAccuracy()} is TP / (TP + FP + FN) and
     *           {@link #getSpecificity()} is 0 or {@code NaN}.
     */
    public ClassificationMetrics(ConfusionMatrix confMatrix, String classLabel, int classIdx) {
        this.classLabel = classLabel;
        this.classIdx =classIdx;
        this.confusionMatrix = confMatrix;
        this.truePositive = confMatrix.getTruePositive(classIdx);
        this.trueNegative = confMatrix.getTrueNegative(classIdx);
        this.falsePositive = confMatrix.getFalsePositive(classIdx);
        this.falseNegative = confMatrix.getFalseNegative(classIdx);
        this.total = falseNegative + falsePositive + trueNegative + truePositive; // + none? ovo toal nije tacno treba sabrati sve! Celu matricu da li da imam none uopste? gde njih da racunam

        this.set(ConfusionMatrix.TRUE_POSITIVE, truePositive);
        this.set(ConfusionMatrix.TRUE_NEGATIVE, trueNegative);
        this.set(ConfusionMatrix.FALSE_POSITIVE, falsePositive);
        this.set(ConfusionMatrix.FALSE_NEGATIVE, falseNegative);   
    }    

    /**
     * Creates metrics from the four counts. Note the order of the
     * parameters.
     *
     * @param trueNegative TN
     * @param falsePositive FP
     * @param falseNegative FN
     * @param truePositive TP
     */
    public ClassificationMetrics(int trueNegative, int falsePositive, int falseNegative, int truePositive) {
        this.truePositive = truePositive;
        this.trueNegative = trueNegative;
        this.falsePositive = falsePositive;
        this.falseNegative = falseNegative;
        this.total = falseNegative + falsePositive + trueNegative + truePositive;
        
        this.set(ConfusionMatrix.TRUE_POSITIVE, truePositive);
        this.set(ConfusionMatrix.TRUE_NEGATIVE, trueNegative);
        this.set(ConfusionMatrix.FALSE_POSITIVE, falsePositive);
        this.set(ConfusionMatrix.FALSE_NEGATIVE, falseNegative);           
    }    
  
    
    /**
     * Returns the class these metrics are for.
     *
     * @return the class name; {@code "Macro Average"} for the average that
     *         {@link ClassifierEvaluator} returns; {@code null} if none was
     *         set
     */
    public String getClassLabel() {
        return classLabel;
    }
       

    /**
     * Sets the class these metrics are for.
     *
     * @param classLabel the class name
     */
    public void setClassLabel(String classLabel) {
        this.classLabel = classLabel;
    }

    /**
     * Returns the index of the class in the confusion matrix.
     *
     * @return the index; 0 unless created for one class of a multiclass
     *         matrix
     */
    public int getClassIdx() {
        return classIdx;
    }
    
    
    
    /**
     * Returns the confusion matrix these metrics came from.
     *
     * @return the matrix, or {@code null} if created from counts
     */
    public ConfusionMatrix getConfusionMatrix() {
        return confusionMatrix;
    }    

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#accuracy">accuracy</a>:
     * (TP + TN) / total, the share of correct predictions. It can mislead
     * when one class is much more common than the others; see
     * {@link #getBalancedAccuracy()}.
     *
     * @return the accuracy, 0 if there are no examples
     */
    public float getAccuracy() {
        if (total == 0) return 0;
        return (truePositive + trueNegative) / total;
    }

    /**
     * Returns the error rate: (FP + FN) / total, which is 1 - accuracy.
     *
     * @return the error rate, 0 if there are no examples
     */
    public float getErrorRate() {
        if (total == 0) return 0;        
        return (falsePositive + falseNegative) / total;
    }


    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#precision">precision</a>: TP / (TP + FP),
     * how often a positive prediction is right.
     *
     * @return the precision, 0 if there are no examples
     */
    public float getPrecision() {
        if (total == 0) return 0;        
        return truePositive / (truePositive + falsePositive);
    }

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#recall">recall</a> (sensitivity, true
     * positive rate): TP / (TP + FN), how many of the positive examples are
     * found.
     *
     * @return the recall, 0 if there are no examples
     */
    public float getRecall() {
        if (total == 0) return 0;        
         return truePositive / (truePositive + falseNegative);
    }

    /**
     * Returns the specificity (true negative rate): TN / (TN + FP), how many
     * of the negative examples are predicted as negative.
     *
     * @return the specificity
     */
    public float getSpecificity() {
        return trueNegative / (trueNegative + falsePositive);
    }

    /**
     * Returns the <a href="https://www.deepnetts.com/cookbook/glossary/#f1-score">F1 score</a>: the harmonic mean of
     * precision and recall, 2PR / (P + R).
     *
     * @return the F1 score, 0 instead of {@code NaN}
     */
    public float getF1Score() {
        float precision = getPrecision();
        float recall = getRecall();
        
        final float f1 = 2 * ((precision * recall) / (precision + recall));
        
        if (Double.isNaN(f1))
            return 0;
        else
            return f1;        
    }
    
    /**
     * Returns the F-beta score: (b&sup2; + 1)PR / (b&sup2;P + R). A beta above
     * 1 weighs recall more, below 1 precision more; 1 gives the F1 score.
     *
     * @param beta the weight of recall, a whole number
     * @return the score, 0 instead of {@code NaN}
     */
    public float getFScore(int beta) {
        float precision = getPrecision();
        float recall = getRecall();        
        
        float f = ((beta * beta + 1) * precision * recall)
                / (float)(beta * beta * precision + recall);
        
        if (Double.isNaN(f))
            return 0;
        else
            return f;
    }    

    /**
     * Returns the number of examples: TP + TN + FP + FN.
     *
     * @return the total
     */
    public int getTotal() {
        return (int)total;
    }

    /**
     * Returns the false positive rate (fall-out): FP / (FP + TN), the share
     * of negative examples predicted as positive.
     *
     * @return the false positive rate
     */
    public float getFalsePositiveRate() {
        return falsePositive / (falsePositive + trueNegative);
    }
        
    /**
     * Returns how common the positive class is: (TP + FN) / total.
     *
     * @return the share of positive examples
     */
    public float positiveFreqency() {
        return (truePositive+falseNegative) / total;
    }

    /**
     * Returns how common the negative class is: (TN + FP) / total.
     *
     * @return the share of negative examples
     */
    public float negativeFreqency() {
        return (trueNegative+falsePositive) / total;
    }    

    /**
     * Returns the false negative rate: FN / (FN + TP), the share of positive
     * examples predicted as negative, which is 1 - recall.
     *
     * @return the false negative rate
     */
    public float getFalseNegativeRate() {
        return falseNegative / (falseNegative + truePositive );
    }

    /**
     * Returns the false discovery rate: FP / (FP + TP), the share of positive
     * predictions that are wrong, which is 1 - precision.
     *
     * @return the false discovery rate
     */
    public float getFalseDiscoveryRate() {
        return falsePositive / (falsePositive+truePositive);
    }
        
    /**
     * Returns the Matthews correlation coefficient, a balanced measure that
     * works even when the classes have very different sizes: 1 is perfect,
     * 0 no better than chance, -1 always wrong.
     *
     * @return the coefficient; {@code NaN} if a row or column of the
     *         two-class matrix is empty
     * @see <a href="https://en.wikipedia.org/wiki/Phi_coefficient">Matthews
     *      correlation coefficient (Wikipedia)</a>
     */
    public double getMatthewsCorrelationCoefficient() {
        return (truePositive * trueNegative - falsePositive * falseNegative) /
                (sqrt((truePositive + falsePositive) * (truePositive + falseNegative) * (trueNegative + falsePositive) * (trueNegative + falseNegative)));
    }
    
    /**
     * Returns the balanced accuracy: the mean of recall and specificity. Use
     * it instead of accuracy when one class is much more common. If there are
     * no negative (or no positive) examples, returns recall (or specificity)
     * alone.
     *
     * @return the balanced accuracy
     */
    public double getBalancedAccuracy() {
        if (trueNegative == 0 && falsePositive == 0)
            return truePositive / (truePositive + falseNegative);
        
        if (truePositive == 0 && falseNegative == 0)
            return trueNegative / (trueNegative + falsePositive);

        return 0.5 * (truePositive / (truePositive + falseNegative) + trueNegative / (trueNegative + falsePositive));
    }
    
    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();

        sb.append("Class: ").append(classLabel).append(System.lineSeparator());
        sb.append("Total items: ").append(getTotal()).append(System.lineSeparator());
        sb.append("True positive:").append(truePositive).append(" ").append(descriptions.get(ConfusionMatrix.TRUE_POSITIVE)).append(System.lineSeparator());
        sb.append("True negative:").append(trueNegative).append(" ").append(descriptions.get(ConfusionMatrix.TRUE_NEGATIVE)).append(System.lineSeparator());
        sb.append("False positive:").append(falsePositive).append(" ").append(descriptions.get(ConfusionMatrix.FALSE_POSITIVE)).append(System.lineSeparator());
        sb.append("False negative:").append(falseNegative).append(" ").append(descriptions.get(ConfusionMatrix.FALSE_NEGATIVE)).append(System.lineSeparator());
        sb.append("Accuracy (ACC): ").append(getAccuracy()).append(" ").append(descriptions.get(ACCURACY)).append(System.lineSeparator());
        sb.append("Precision (PPV): ").append(getPrecision()).append(" ").append(descriptions.get(PRECISION)).append(System.lineSeparator());
        sb.append("Recall: ").append(getRecall()).append(" ").append(descriptions.get(RECALL)).append(System.lineSeparator());
        sb.append("F1 Score: ").append(getF1Score()).append(" ").append(descriptions.get(F1SCORE)).append(System.lineSeparator());        
        sb.append("Specificity (TNR): ").append(getSpecificity()).append(" ").append(descriptions.get("Specificity")).append(System.lineSeparator());
        sb.append("Fall-out (FPR): ").append(getFalsePositiveRate()).append(" ").append(descriptions.get("FalsePositiveRate")).append(System.lineSeparator());
        sb.append("False negative rate (FNR): ").append(getFalseNegativeRate()).append(" ").append(descriptions.get("FalseNegativeRate")).append(System.lineSeparator());
        // removed because tn is zero and then it gets negative
        //   sb.append("Matthews correlation Coefficient (MCC): ").append(getMatthewsCorrelationCoefficient()).append(" ").append("1=perfect, 0=same as random guess, -1=very bad ").append(System.lineSeparator());
        return sb.toString();
    }


    /**
     * Averages of the main metrics, from
     * {@link ClassificationMetrics#average(ClassificationMetrics[])}.
     */
    public final static class Stats {
        /**
         * The average accuracy.
         */
        public double accuracy=0;
        /**
         * The average precision.
         */
        public double precision=0;
        /**
         * The average recall.
         */
        public double recall=0;
        /**
         * The average F1 score.
         */
        public double fScore=0;
        /**
         * Not computed; always 0.
         */
        public double mserror=0; // classification?
        /**
         * Not computed; always 0.
         */
        public double correlationCoefficient = 0; // stats?

        @Override
        public String toString() {
            return "Stats{" + "accuracy=" + accuracy + ", precision=" + precision + ", recall=" + recall + ", fScore=" + fScore + ", mserror=" + mserror + ", corelationCoefficient=" + correlationCoefficient + '}';
        }
    }

    /**
     * Creates metrics from a confusion matrix: one object for a two-class
     * matrix (with the label of class 0), otherwise one per class, each
     * treating its class as positive.
     *
     * @param confusionMatrix the matrix
     * @return the metrics
     * @implNote For more than two classes, TN of every class is the count at
     *           (0, 0).
     */
    public static ClassificationMetrics[] createFrom(ConfusionMatrix confusionMatrix) {

        int classCount = confusionMatrix.getClassCount();
        if (classCount == 2) { // binary classification
            ClassificationMetrics[] measures = new ClassificationMetrics[1];
            String[] classLabels = confusionMatrix.getClassLabels();

                int tp = confusionMatrix.getTruePositive();
                int tn = confusionMatrix.getTrueNegative();
                int fp = confusionMatrix.getFalsePositive();
                int fn = confusionMatrix.getFalseNegative();

            measures[0] = new ClassificationMetrics(tn, fp, fn, tp);
            measures[0].setClassLabel(classLabels[0]);

            return measures;

        } else { // multiclass classification
            ClassificationMetrics[] measures = new ClassificationMetrics[classCount];
            String[] classLabels = confusionMatrix.getClassLabels();

            for(int clsIdx=0; clsIdx<confusionMatrix.getClassCount(); clsIdx++) { // for each class
                // ove metode mozda ubaciti u matricu Confusion matrix - najbolje tako
                int tp = confusionMatrix.getTruePositive(clsIdx);
                int tn = confusionMatrix.getTrueNegative(clsIdx);
                int fp = confusionMatrix.getFalsePositive(clsIdx);
                int fn = confusionMatrix.getFalseNegative(clsIdx);

                measures[clsIdx] = new ClassificationMetrics(tn, fp, fn, tp);
                measures[clsIdx].setClassLabel(classLabels[clsIdx]);
            }
            return measures;
        }

    }



    /**
     * Averages accuracy, precision, recall and F1 score: the sums are
     * divided by the number of different class labels in {@code results}.
     *
     * @param results the metrics to average, one per class
     * @return the averages
     */
    public static ClassificationMetrics.Stats average(ClassificationMetrics[] results) {
        List<String> classLabels = new ArrayList<>();
         ClassificationMetrics.Stats average = new ClassificationMetrics.Stats();
          double count = 0;
            for (ClassificationMetrics cm : results) {
                average.accuracy += cm.getAccuracy();
                average.precision += cm.getPrecision();
                average.recall += cm.getRecall();
                average.fScore += cm.getF1Score();
//                average.mserror += er.getMeanSquareError();

                if(!classLabels.contains(cm.getClassLabel()))
                    classLabels.add(cm.getClassLabel());
            }
            count++;

        count = count * classLabels.size(); // * classes count
        average.accuracy = average.accuracy / count;
        average.precision = average.precision / count;
        average.recall = average.recall / count;
        average.fScore = average.fScore / count;
        average.mserror = average.mserror / count;

        return average;
    }


//    private static double[] createFScoresForEachClass(double[] precisions, double[] recalls) {
//        double[] fScores = new double[precisions.length];
//
//        for (int i = 0; i < precisions.length; i++) {
//            fScores[i] = 2 * (precisions[i] * recalls[i]) / (precisions[i] + recalls[i]);
//        }
//
//        return fScores;
//    }


//    private static double safelyDivide(double x, double y) {
//        double divisor = x == 0.0 ? 1 : x;
//        double divider = y == 0.0 ? 1.0 : y;
//        return divisor / divider;
//    }


}