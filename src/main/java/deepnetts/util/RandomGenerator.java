package deepnetts.util;

import java.util.Random;

/**
 * The one random number generator the whole library uses: for initial
 * weights, shuffling and splitting data.
 *
 * <p>It starts with the seed 123, so runs repeat by default. A network
 * builder's {@code randomSeed(long)} calls {@link #initSeed}.
 *
 * <pre>{@code
 * RandomGenerator.getDefault().initSeed(42);   // before building networks
 * }</pre>
 *
 * @implNote Being global, a new seed affects every network and data set
 *           in the program.
 * @since 4.0.0
 */
public class RandomGenerator {
    // verovatno ne bi trebalo singleton ako ima vise mreza itd.
    private static RandomGenerator instance;
    
    private Random randomGen =  new Random(123);
        
    /**
     * Prevent instantiation of this class
     */
    private RandomGenerator() { }
    
    /**
     * Returns the shared instance.
     *
     * @return the shared instance
     */
    public final static RandomGenerator getDefault() {
        if (instance == null) {
            instance = new RandomGenerator();
        }
        
        return instance;
    }
    
    /**
     * Returns the underlying Java generator.
     *
     * @return the generator; replaced by {@link #initSeed}
     */
    public Random getRandom() {
        return  randomGen;
    }    
    
    /**
     * Restarts the generator with the given seed.
     *
     * @param seed the seed
     */
    public void initSeed(long seed)  {
        randomGen = new Random(seed);
    }
    
    /**
     * Returns a uniform random number from 0 (inclusive) to 1 (exclusive).
     *
     * @return the number
     */
    public float nextFloat() {
        return randomGen.nextFloat();
    }
    
    /**
     * Returns a normal random number with mean 0 and standard deviation 1.
     *
     * @return the number
     */
    public float nextGaussian() {
        return (float)randomGen.nextGaussian();
    }    
    
    /**
     * Returns a random {@code int} from the whole range.
     *
     * @return the number
     */
    public int nextInt() {
        return randomGen.nextInt();
    }
    

    

}
