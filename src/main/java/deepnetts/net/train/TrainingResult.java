package deepnetts.net.train;

import deepnetts.eval.ClassificationMetrics;
import deepnetts.eval.RegressionMetrics;
import deepnetts.util.Json;
import java.util.Enumeration;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Properties;
import javax.visrec.ml.eval.EvaluationMetrics;
import static javax.visrec.ml.eval.EvaluationMetrics.ACCURACY;

/**
 * The outcome of one training run: the settings used, the number of
 * epochs, the final loss and the evaluation metrics. Cross-validation
 * and hyperparameter search return a list of these, one per run.
 *
 * @see KFoldCrossValidation#getTrainingResults()
 * @since 4.0.0
 */
public class TrainingResult {
            
    /**
     * The settings of this run.
     */
    private final Properties properties; // various additional training settings / parameters used for training
    /**
     * The number of epochs trained.
     */
    private final int epochs;
    /**
     * The training loss after the last epoch.
     */
    private final float loss;
    /**
     * The evaluation metrics on the validation data.
     */
    private final EvaluationMetrics evalMetrics;

    /**
     * Creates a training result.
     *
     * @param properties the settings of the run, such as the learning rate
     * @param epochs the number of epochs trained
     * @param loss the training loss after the last epoch
     * @param evalMetrics the evaluation metrics
     */
    public TrainingResult(Properties properties, int epochs, float loss, EvaluationMetrics evalMetrics) {
        this.properties = properties;
        this.epochs = epochs;
        this.loss = loss;
        this.evalMetrics = evalMetrics;
    }
        
    /**
     * Returns the evaluation metrics.
     *
     * @return the metrics
     */
    public EvaluationMetrics getEvaluationMetrics() {
        return evalMetrics;
    }

    /**
     * Returns the number of epochs trained.
     *
     * @return the number of epochs
     */
    public int getEpochs() {
        return epochs;
    }

    /**
     * Returns the training loss after the last epoch.
     *
     * @return the loss
     */
    public float getLoss() {
        return loss;
    }


    /**
     * Returns the settings of this run.
     *
     * @return the settings; the object itself, not a copy
     */
    public Properties getProperties() {
        return properties;
    }

    /**
     * Returns the settings, epochs, loss and metrics as one line of text.
     *
     * @return the description
     */
    @Override
    public String toString() {
        // resi formatiranje ovoga da bude citljivo - mozda posebna metoda asJson ili asCSV
        return "TrainingResult{" + "settings=" + properties + ", epochs=" + epochs + ", loss=" + loss + ", performanceMeasure=" + evalMetrics + '}';
    }
    
    /**
     * Returns this result as a JSON object: the epochs, the loss, every
     * setting, and the main metrics, in this order. For classification the
     * metrics are {@code accuracy}, {@code precision}, {@code recall} and
     * {@code fscore}; for regression {@code r2}, {@code mse}, {@code rmse}
     * and {@code mae}.
     *
     * <pre>{@code
     * {"epochs":20,"loss":0.178,"fold":0,"accuracy":1.0,"precision":1.0,...}
     * }</pre>
     *
     * <p>A loss or metric that is {@code NaN} or infinite is written as
     * {@code null}, because JSON has no way to write it.
     *
     * @return the JSON text, on one line
     * @throws ClassCastException if a setting has a key that is not a string
     * @implNote A setting named like another entry, such as {@code "loss"},
     *           shares its key, and the value added later is the one written.
     * @see Json#write(Object)
     */
    public String asJson() {
        Map<String, Object> jsonObj = new LinkedHashMap<>();
        
        jsonObj.put("epochs", epochs);
        jsonObj.put("loss", loss);
        
        // settings
        Enumeration en = properties.keys();
        while(en.hasMoreElements()) {
            String key = (String)en.nextElement();
            jsonObj.put(key, properties.get(key));
        }
        
        if (evalMetrics instanceof ClassificationMetrics) {
           // ClassificationMetrics clsMetrics = (ClassificationMetrics)evalMetrics;
            jsonObj.put("accuracy", evalMetrics.get(ACCURACY));
            jsonObj.put("precision", evalMetrics.get(EvaluationMetrics.PRECISION));
            jsonObj.put("recall", evalMetrics.get(EvaluationMetrics.RECALL));
            jsonObj.put("fscore", evalMetrics.get(EvaluationMetrics.F1SCORE));
        } else if (evalMetrics instanceof RegressionMetrics) {
            jsonObj.put("r2", evalMetrics.get(EvaluationMetrics.R_SQUARED));
            jsonObj.put("mse", evalMetrics.get(EvaluationMetrics.MEAN_SQUARED_ERROR));
            jsonObj.put("rmse", evalMetrics.get(EvaluationMetrics.ROOT_MEAN_SQUARED_ERROR));
            jsonObj.put("mae", evalMetrics.get(EvaluationMetrics.MEAN_ABSOLUTE_ERROR));
        }
                
        return Json.write(jsonObj);
    }
    
    
    
}
