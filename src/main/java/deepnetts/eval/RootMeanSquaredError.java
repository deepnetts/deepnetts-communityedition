package deepnetts.eval;

/**
 * Accumulates the root mean squared error over a series of predictions.
 *
 * <pre>{@code
 * RootMeanSquaredError rmse = new RootMeanSquaredError();
 * rmse.add(predicted, target);   // once per example
 * float value = rmse.getTotal();
 * }</pre>
 *
 * @implNote The squared errors are divided by the number of examples,
 *           not of values, so with several outputs the result is larger
 *           than the usual RMSE.
 * @since 4.0.0
 */
public class RootMeanSquaredError {
    
    private float totalSum;
    private float patternCount=0;
    
    /**
     * Adds the squared errors of one example.
     *
     * @param predicted the predicted values
     * @param target the target values, as many as {@code predicted}
     */
    public void add(float[] predicted, float[] target) {
        for(int i=0; i<predicted.length; i++)
            totalSum += Math.pow((predicted[i] - target[i]), 2);
        
        patternCount++;
    }
    
    
    /**
     * Returns the square root of the summed squared errors divided by the
     * number of examples added.
     *
     * @return the RMSE; {@code NaN} if nothing was added
     */
    public float getTotal() {
        return (float)Math.sqrt(totalSum / patternCount);
    }
    
}