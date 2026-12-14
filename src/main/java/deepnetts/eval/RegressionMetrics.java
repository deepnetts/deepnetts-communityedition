package deepnetts.eval;

import java.util.HashMap;
import javax.visrec.ml.eval.EvaluationMetrics;

/**
 * Regression metrics, filled by {@link RegresionEvaluator}.
 *
 * <p>Each setter for R squared, MSE, RMSE and MAE also stores its value
 * under the matching {@link EvaluationMetrics} key, so {@link #get(String)}
 * works for those four. See {@link RegresionEvaluator} for the formulas.
 *
 * @since 4.0.0
 */
public class RegressionMetrics extends EvaluationMetrics {
    private float maxError,
                  r2,
                  meanSquaredError,
                  rootMeanSquaredError,
                  squaredErrorSum,
                  meanAbsoluteError,
                  meanAbsolutePercentageError, 
                  residualStandardError, 
                  fStat;
    
    private static final HashMap<String, String> descriptions;
    
    static {
        descriptions = new HashMap<>();
        descriptions.put("maxError", "The biggest error in prediction by the regression model");
        descriptions.put("r2", "Proportion of variance explained by the model. Intuitively how much the model prediction is better than using the mean value as prediction. A value between 0 and 1, where 1 is the best and 0 worst ");
        descriptions.put("meanSquaredError", "Mean/average value of squared errors (the difference betwen actual and predicted value). Highly sensitive to large errors and outliers in inputs. The lower the better ideally 0.");
        descriptions.put("rootMeanSquaredError", "Squared root of the meanSquaredError. But in the same units as observerd value, makes it easier to interpret, and it is less sensitive to large error values. The lower the better ideally 0.");
        descriptions.put("squaredErrorSum", "Total sum of squared errors. The lower the better.");
        descriptions.put("meanAbsoluteError", "Average error. Less sensitive to larger errors and outliers than meanSquaredError. The lower the better ideally 0.");
        descriptions.put("meanAbsolutePercentageError", "Mean/average of the absolute errors relative to their targets.Sensitive to relative erors");
    }
    
    /**
     * Returns <a href="https://www.deepnetts.com/cookbook/glossary/#r-squared-r2">R squared</a>: 1 for perfect
     * predictions, 0 for no better than always predicting the mean, and
     * negative for worse.
     *
     * @return R squared
     */
    public float getR2() {
        return r2;
    }

    /**
     * Sets R squared.
     *
     * @param r2 the value
     */
    public void setR2(float r2) {
        this.r2 = r2;
        set(EvaluationMetrics.R_SQUARED, r2);    
        
    }

    /**
     * Returns the mean squared error.
     *
     * @return the MSE
     */
    public float getMeanSquaredError() {
        return meanSquaredError;
    }

    /**
     * Sets the mean squared error.
     *
     * @param meanSquaredError the value
     */
    public void setMeanSquaredError(float meanSquaredError) {
        this.meanSquaredError = meanSquaredError;
        this.set(EvaluationMetrics.MEAN_SQUARED_ERROR, meanSquaredError); // for compatibility with EvaluationMetrics from visrec
    }

    /**
     * Returns the root mean squared error, in the units of the target.
     *
     * @return the RMSE
     */
    public float getRootMeanSquaredError() {
        return rootMeanSquaredError;
    }

    /**
     * Sets the root mean squared error.
     *
     * @param rootMeanSquaredError the value
     */
    public void setRootMeanSquaredError(float rootMeanSquaredError) {
        this.rootMeanSquaredError = rootMeanSquaredError;
        this.set(EvaluationMetrics.ROOT_MEAN_SQUARED_ERROR, rootMeanSquaredError); // for compatibility with EvaluationMetrics from visrec        
    }

    /**
     * Returns the mean absolute error, in the units of the target.
     *
     * @return the MAE
     */
    public float getMeanAbsoluteError() {
        return meanAbsoluteError;
    }

    /**
     * Sets the mean absolute error.
     *
     * @param meanAbsoluteError the value
     */
    public void setMeanAbsoluteError(float meanAbsoluteError) {
        this.meanAbsoluteError = meanAbsoluteError;
        this.set(EvaluationMetrics.MEAN_ABSOLUTE_ERROR, meanAbsoluteError); // for compatibility with EvaluationMetrics from visrec                
    }

    /**
     * Returns the mean absolute percentage error, as a fraction.
     *
     * @return the MAPE (0.05 means 5%)
     */
    public float getMeanAbsolutePercentageError() {
        return meanAbsolutePercentageError;
    }

    /**
     * Returns the sum of the squared errors.
     *
     * @return the sum
     */
    public float getSquaredErrorSum() {
        return squaredErrorSum;
    }

    /**
     * Sets the sum of the squared errors.
     *
     * @param squaredErrorSum the value
     */
    public void setSquaredErrorSum(float squaredErrorSum) {
        this.squaredErrorSum = squaredErrorSum;
    }

    /**
     * Sets the mean absolute percentage error.
     *
     * @param meanAbsolutePercentageError the value, as a fraction
     */
    public void setMeanAbsolutePercentageError(float meanAbsolutePercentageError) {
        this.meanAbsolutePercentageError = meanAbsolutePercentageError;
    }

    /**
     * Returns the largest absolute error.
     *
     * @return the largest error
     */
    public float getMaxError() {
        return maxError;
    }

    /**
     * Sets the largest absolute error.
     *
     * @param maxError the value
     */
    public void setMaxError(float maxError) {
        this.maxError = maxError;
    }

    /**
     * Returns the residual standard error.
     *
     * @return the value set, 0 by default; the evaluator does not compute
     *         it
     */
    public float getResidualStandardError() {
        return residualStandardError;
    }

    /**
     * Sets the residual standard error.
     *
     * @param residualStandardError the value
     */
    public void setResidualStandardError(float residualStandardError) {
        this.residualStandardError = residualStandardError;
    }

    /**
     * Returns the F statistic.
     *
     * @return the value set, 0 by default; the evaluator does not compute
     *         it
     */
    public float getFStat() {
        return fStat;
    }

    /**
     * Sets the F statistic.
     *
     * @param fStat the value
     */
    public void setFStat(float fStat) {
        this.fStat = fStat;
    }
    
    

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        
        sb.append("RegressionMetrics{").append(System.lineSeparator()).
                append("r2=").append(r2).append(" ").append(descriptions.get("r2")).append(System.lineSeparator()).
                append("meanSquaredError=").append(meanSquaredError).append(" ").append(descriptions.get("meanSquaredError")).append(System.lineSeparator()).
                append("rootMeanSquaredError=").append(rootMeanSquaredError).append(" ").append(descriptions.get("rootMeanSquaredError")).append(System.lineSeparator()).
                append("squaredErrorSum=").append(squaredErrorSum).append(" ").append(descriptions.get("squaredErrorSum")).append(System.lineSeparator()).
                append("meanAbsoluteError=").append(meanAbsoluteError).append(" ").append(descriptions.get("meanAbsoluteError")).append(System.lineSeparator()).
                append("meanAbsolutePercentageError=").append(meanAbsolutePercentageError).append(" ").append(descriptions.get("meanAbsolutePercentageError")).append(System.lineSeparator()).
                append("maxError=").append(maxError).append(" ").append(descriptions.get("maxError")).append(System.lineSeparator());
     
        return sb.toString();
    }
       
}