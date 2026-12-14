package deepnetts.eval;

import deepnetts.net.NeuralNetwork;
import javax.visrec.ml.data.DataSet;
import javax.visrec.ml.eval.EvaluationMetrics;
import deepnetts.data.MLDataItem;

/**
 * Static methods to evaluate a network with one call.
 *
 * <pre>{@code
 * RegressionMetrics m = Evaluators.evaluateRegressor(net, testSet);
 * System.out.println(m.getRootMeanSquaredError());
 * }</pre>
 *
 * @since 4.0.0
 */
public class Evaluators {

    private Evaluators() { }

    /**
     * Evaluates a regression network on a test set.
     *
     * @param neuralNet the network
     * @param testSet the test set; only the first output and target are
     *        used
     * @return the regression metrics
     * @see RegresionEvaluator
     */
    public static RegressionMetrics evaluateRegressor(NeuralNetwork<?> neuralNet, DataSet<? extends MLDataItem> testSet) {
        RegresionEvaluator eval = new RegresionEvaluator();
        return (RegressionMetrics) eval.evaluate(neuralNet, testSet);
    }

    /**
     * Evaluates a classifier on a test set.
     *
     * @param neuralNet the network
     * @param testSet the test set, with target column names
     * @return the metrics; for more than two classes, the macro average
     * @see ClassifierEvaluator
     */
    public static ClassificationMetrics evaluateClassifier(NeuralNetwork<?> neuralNet, DataSet<? extends MLDataItem> testSet) {
        ClassifierEvaluator eval = new ClassifierEvaluator();
         return eval.evaluate(neuralNet, testSet);
    }

}
