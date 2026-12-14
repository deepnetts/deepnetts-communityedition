package deepnetts.net.weights;

import deepnetts.util.RandomGenerator;

/**
 * Static methods that fill an array with random starting weights.
 *
 * <pre>{@code
 * float[] w = new float[50 * 10];   // 50 inputs, 10 neurons
 * RandomWeights.he(w, 50);          // normal, mean 0, std sqrt(2 / 50)
 * }</pre>
 *
 * <p>Each method fills the whole array from one distribution and
 * overwrites what was there.
 *
 * @see deepnetts.util.RandomGenerator
 * @since 4.0.0
 */
public class RandomWeights {
    
    private static RandomGenerator randomGen =  RandomGenerator.getDefault();
    
    /**
     * Restarts the shared random generator with the given seed. The same seed
     * gives the same weights and the same data shuffles.
     *
     * @param seed the seed
     * @apiNote The generator is shared by everything in Deep Netts, so this
     *          also changes the order of {@code shuffle()} and
     *          {@code split(...)}.
     */
    public static void initSeed(long seed) {
        RandomGenerator.getDefault().initSeed(seed);
    }
        
    /**
     * Fills the array with uniform random values in [-0.5, 0.5).
     *
     * @param array the array to fill
     */
    public static void randomize(float[] array) {
        for (int i = 0; i < array.length; i++) {
           array[i] = randomGen.nextFloat() - 0.5f;
        }
    }
  
        
    /**
     * Fills the array with uniform random values and rescales them so that
     * the length (L2 norm) of the whole array is
     * 0.7 &times; {@code hidden}<sup>1/{@code input}</sup>.
     *
     * @param array the array to fill
     * @param input the number of inputs
     * @param hidden the number of hidden neurons
     * @apiNote This is the Nguyen-Widrow method, but it scales the whole
     *          array at once instead of each neuron's weights. No layer uses
     *          it.
     */
    public static void widrowHoff(float[] array, float input, float hidden) {         
        randomize(array);
        float beta = 0.7f * (float)Math.pow(hidden, 1/input);   //1/input* 
        
        float weightsNorm =0;
        for (int i = 0; i < array.length; i++) {
            weightsNorm += array[i]*array[i];
        }
        weightsNorm = (float)Math.sqrt(weightsNorm);
        
        for (int i = 0; i < array.length; i++) {
            array[i] = (beta*array[i]) / weightsNorm;
        }
    }    
    
    
    /**
     * Fills the array with uniform random values in
     * [-1/&radic;n, 1/&radic;n], where n is the number of inputs: a common
     * heuristic from Glorot and Bengio (2010).
     *
     * @param weights the array to fill
     * @param numInputs the number of inputs of each neuron
     * @throws IllegalArgumentException if {@code numInputs} is 0
     * @see <a href="https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf">Glorot
     *      and Bengio, 2010</a>
     */
    public static void uniform(float[] weights, int numInputs) {        
        if (numInputs==0) throw new IllegalArgumentException("Number of inputs for uniform randomization cannot be zero!");
        
        float min = -1 / (float)Math.sqrt(numInputs);
        float max = 1 / (float)Math.sqrt(numInputs);
      
        for (int i = 0; i < weights.length; i++) {
           weights[i] =  min + (randomGen.nextFloat()* (max-min));
        }        
    }
    
    /**
     * Fills the array with uniform random values in [min, max).
     *
     * @param weights the array to fill
     * @param min the smallest value
     * @param max the largest value; must be greater than {@code min},
     *        otherwise the result is unspecified
     */
    public static void uniform(float[] weights, float min, float max) {              
       for (int i = 0; i < weights.length; i++) {
           weights[i] =  min + (randomGen.nextFloat()* (max-min));
       }             
    }
    

    /**
     * Fills the array with <i>He</i> initialization: normal random values
     * with mean 0 and standard deviation &radic;(2/n), where n is the number
     * of inputs. Made for ReLU layers, which zero half of their inputs.
     *
     * @param weights the array to fill
     * @param numInputs the number of inputs of each neuron; must be greater
     *        than 0, otherwise the result is unspecified
     * @see <a href="https://arxiv.org/abs/1502.01852">He et al., 2015</a>
     */
    public static void he(float[] weights, int numInputs) {      
        gaussian(weights, 0, (float)Math.sqrt(2.0f/numInputs));
    }    
    
    // Box–Muller transform
    // https://www.javamex.com/tutorials/random_numbers/gaussian_distribution_2.shtml
    // http://mathworld.wolfram.com/Box-MullerTransformation.html
    // https://stackoverflow.com/questions/19944111/creating-a-gaussian-random-generator-with-a-mean-and-standard-deviation    
      // 70% of values will be between -1 and 1
    /**
     * Fills the array with normal (Gaussian) random values.
     *
     * @param weights the array to fill
     * @param mean the mean
     * @param std the standard deviation
     */
    public static void gaussian(float[] weights, float mean, float std) {      
       for (int i = 0; i < weights.length; i++) {
           weights[i] =  randomGen.nextGaussian()*std + mean;       
       }
    }   
    
    // 70% of values will be between -1 and 1
    // zero mean, 1 std
    /**
     * Fills the array with standard normal random values: mean 0, standard
     * deviation 1, so about 68% of them are between -1 and 1.
     *
     * @param weights the array to fill
     */
    public static void normal(float[] weights) {      
       gaussian(weights, 0, 1); 
    }     
    
     /**
      * Fills the array with <i>Xavier</i> (Glorot) initialization: uniform
      * random values in [-a, a] with a = &radic;(6 / (in + out)). It keeps the
      * signal's size about the same through layers with tanh or sigmoid.
      *
      * @param weights the array to fill
      * @param numIn the number of inputs of the layer
      * @param numOut the number of neurons of the layer
      * @see <a href="https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf">Glorot
      *      and Bengio, 2010</a>
      */
     public static void xavier(float[] weights, int numIn, int numOut) {
        float min = (float)-Math.sqrt( 6 / (float)(numIn+numOut));
        float max = (float)Math.sqrt( 6 / (float)(numIn+numOut));
        // zasto je ovde 6 / ? da li je ta vrednost fiksna best practice za sta???
        
        // ovo ne bi trebalo za celu matricu vec za svaki row da ima normalnu distribuciju skaliranu na normal
        for (int i = 0; i < weights.length; i++) {
           weights[i] =  min + (randomGen.nextFloat() * (max-min));
        }                       
    }
}
