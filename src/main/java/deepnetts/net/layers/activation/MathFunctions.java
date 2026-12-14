package deepnetts.net.layers.activation;

/**
 * Static math functions used in training.
 *
 * @since 4.0.0
 */
public class MathFunctions {
   
    // prevent instantiation
    private MathFunctions() { }
                
    /**
     * Returns the derivative of the absolute value {@code |w|}: -1 for negative
     * {@code w}, 1 for positive {@code w}, and 0 for 0. Layers use it for L1
     * regularization, which adds the absolute values of the weights to the
     * loss.
     *
     * @param w the value, usually a weight
     * @return -1, 0 or 1, the sign of {@code w}
     */
    public static  final float absPrime(float w) {
        if (w==0) return 0;
        
        return (w>0?1:-1);
    }
}
