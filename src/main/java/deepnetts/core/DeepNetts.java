package deepnetts.core;

import deepnetts.util.DeepNettsThreadPool;
import java.util.Properties;
import java.util.logging.ConsoleHandler;
import java.util.logging.Formatter;
import java.util.logging.Handler;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

/**
 * The global settings of the Deep Netts engine, one instance per JVM.
 *
 * <p>You don't have to set the number of threads. Each feed-forward or
 * convolutional network chooses it by its size when it is created: a small
 * network uses 1 thread, because sharing little work among threads costs more
 * than it saves. A network with a large layer uses the number of processors
 * / 2 - 1, at least 1 (so 1 on a 4-thread machine, 3 on an 8-thread one). See
 * {@link #getThreadsFor(long)} for the limit.
 *
 * <p>To use the same number for all networks, set it <b>before</b> you create
 * or load them: a network takes its thread pool when it is created.
 *
 * <pre>{@code
 * DeepNetts.getInstance().setMaxThreads(4);
 * FeedForwardNetwork net = FeedForwardNetwork.builder()...build();
 * }</pre>
 *
 * @since 4.0.0
 */
public final class DeepNetts {

    private static DeepNetts instance;

    /**
     * The log of Deep Netts. It prints each message on its own line, without
     * time or level, to the console (standard error). Training logs every
     * epoch at level {@code INFO}; set the level to {@code WARNING} to hide
     * that.
     */
    public static final Logger LOGGER = Logger.getLogger(DeepNetts.class.getName());

    // https://docs.oracle.com/javase/tutorial/essential/environment/sysprop.html
    private final Properties prop;
    private boolean useCuda = false;
    private boolean useVectorAPI = false;
    private boolean debugMode = false;
    /**
     * The number of threads set by the user, or 1 if it was not set.
     */
    private int maxThreads = 1;
    /**
     * Whether the user has set the number of threads.
     */
    private boolean maxThreadsSet = false;
    /**
     * The number of threads of the network that the current thread is creating
     * or loading, or empty at other times.
     */
    private final ThreadLocal<Integer> networkThreads = new ThreadLocal<>();

    /**
     * The size of the largest layer, in multiplications per sample, from which
     * a network uses several threads.
     */
    private static final long LARGE_LAYER = 60_000;

    static {
        LOGGER.setUseParentHandlers(false);
        LOGGER.addHandler(new ConsoleHandler());

        Handler[] handlers = LOGGER.getHandlers();
        for (Handler hnd : handlers) {
            hnd.setFormatter(new Formatter() {
                @Override
                public String format(LogRecord record) {
                    StringBuilder sb = new StringBuilder();
                    sb.append(record.getMessage()).append(System.lineSeparator());
                    return sb.toString();
                }
            });
        }

    }

    private DeepNetts() {
        // load properties from META-INF file that should be generated during the build
        prop = new Properties();
        prop.put("version", "4.0.0");
        prop.put("vendor", "Deep Netts Technologies LLC");
        //  prop.put("multithreaded", "true");        
        prop.put("useCuda", "false");
    }

    /**
     * Returns the global instance, creating it on the first call.
     *
     * @return the instance
     */
    public static DeepNetts getInstance() {
        if (instance == null) {
            instance = new DeepNetts();
        }

        return instance;
    }

    /**
     * Returns one of the properties: {@code version}, {@code vendor},
     * {@code useCuda}, and {@code useVectorAPI} once set.
     *
     * @param propName the property name
     * @return the value, or {@code null} if there is no such property
     */
    public String getProperty(String propName) {
        return prop.getProperty(propName);
    }

    /**
     * Returns the version property.
     *
     * @return {@code "4.0.0"}
     * @implNote The value is fixed in the code and does not follow the
     *           build's version, 4.0.5.
     */
    public String version() {
        return prop.getProperty("version");
    }

    /**
     * Returns the properties.
     *
     * @return the stored object (not a copy); changing it does not change
     *         the settings
     */
    public Properties getProperties() {
        return prop;
    }

    /**
     * Returns whether CUDA (GPU) use is on.
     *
     * @return the setting, {@code false} by default
     */
    public boolean useCuda() {
        return useCuda;
    }

    /**
     * Turns CUDA (GPU) use on or off.
     *
     * @param useCuda {@code true} to use the GPU
     * @apiNote This edition has no GPU support; the setting has no effect.
     */
    public void setUseCuda(boolean useCuda) {
        this.useCuda = useCuda;
        prop.setProperty("useCuda", String.valueOf(useCuda));
    }

    /**
     * Returns whether the Java Vector API is used for tensor math.
     *
     * @return the setting, {@code false} by default
     */
    public boolean useVectorAPI() {
        return useVectorAPI;
    }

    /**
     * Turns use of the Java Vector API on or off, and sets the number of
     * threads to 1.
     *
     * @param useVectorAPI {@code true} to use the Vector API
     * @implNote Do not turn it on: in this edition most tensor operations and
     *           activation functions then silently do nothing.
     *           Turning it off again does not restore the number of
     *           threads: networks keep using 1, whatever their size.
     */
    public void setUseVectorAPI(boolean useVectorAPI) {
        this.useVectorAPI = useVectorAPI;
        prop.setProperty("useVectorAPI", String.valueOf(useVectorAPI));
        setMaxThreads(1);// vector api is only for single threaded
    }

    /**
     * Sets the number of threads that networks created from now on use,
     * whatever their size. If you never call it, each network chooses the
     * number by its size.
     *
     * @param maxThreads the number of threads; 1 turns multithreading off
     * @throws IllegalArgumentException if {@code maxThreads} is less than 1
     * @apiNote Set 1 to train a large convolutional network in batches: with
     *          more threads, creating or loading it fails with
     *          {@code ClassCastException}. A small one uses 1 thread by itself.
     * @implNote The choice by size can't be turned on again after this call.
     *           A network created with 1 thread and trained in batches after
     *           the setting was raised fails with
     *           {@code NullPointerException}, because it has no thread pool.
     */
    public void setMaxThreads(int maxThreads) {
        if (maxThreads < 1) {
            throw new IllegalArgumentException("Max threads must be greater than zero!");
        }
        this.maxThreads = maxThreads;
        maxThreadsSet = true;
        // getMaxThreadsNum
    }

    /**
     * Returns the number of threads set with {@link #setMaxThreads(int)}.
     *
     * @return the number of threads; 1 if it was not set, even though a large
     *         network then uses more
     * @apiNote To see how many threads a network uses, call
     *          {@link deepnetts.net.NeuralNetwork#getThreadPool()} on it.
     * @implNote Inside {@link #runWithMaxThreads(int, Runnable)}, this method
     *           returns the number given there. The layers use it to choose
     *           between single-threaded and multithreaded code.
     */
    public int getMaxThreads() {
        Integer threads = networkThreads.get();
        return threads != null ? threads : maxThreads;
    }

    /**
     * Returns whether the number of threads was set with
     * {@link #setMaxThreads(int)}. If not, each network chooses the number by
     * its size.
     *
     * @return whether it was set
     */
    public boolean isMaxThreadsSet() {
        return maxThreadsSet;
    }

    /**
     * Returns the number of threads for a network of the given size. If the
     * number was set with {@link #setMaxThreads(int)}, that number is returned.
     * Otherwise it is 1 if the largest layer needs fewer than 60,000
     * multiplications per sample, and
     * {@link DeepNettsThreadPool#getMaxThreadsNum()} if it needs 60,000 or
     * more.
     *
     * <p>Example: a fully connected layer with 100 neurons and 784 inputs needs
     * 78,400 multiplications, so its network uses several threads.
     *
     * @param largestLayer the number of multiplications that the largest layer
     *        needs for one sample
     * @return the number of threads
     */
    public int getThreadsFor(long largestLayer) {
        if (maxThreadsSet) {
            return maxThreads;
        }
        return largestLayer < LARGE_LAYER ? 1 : DeepNettsThreadPool.getMaxThreadsNum();
    }

    /**
     * Runs an action in the calling thread. Until it ends,
     * {@link #getMaxThreads()} returns the given number in this thread; other
     * threads are not affected. The number set with
     * {@link #setMaxThreads(int)} does not change.
     *
     * @param threads the number of threads; must be positive, otherwise the
     *        result is unspecified
     * @param action the action
     * @apiNote Networks call this method to prepare their layers for the number
     *          of threads chosen by size. Your own code doesn't need it.
     * @implNote Calls can't be nested: when the inner action ends,
     *           {@link #getMaxThreads()} returns the general setting again, also
     *           in the rest of the outer action.
     */
    public void runWithMaxThreads(int threads, Runnable action) {
        networkThreads.set(threads);
        try {
            action.run();
        } finally {
            networkThreads.remove();
        }
    }

    /**
     * Returns whether the number of threads was set to more than 1.
     *
     * @return whether it is greater than 1; {@code false} if it was not set,
     *         even if a large network uses several threads
     */
    public boolean isMultithreaded() {
        return maxThreads > 1;
    }

    /**
     * Returns the debug flag.
     *
     * @return the flag, {@code false} by default
     */
    public boolean isDebugMode() {
        return debugMode;
    }

    /**
     * Sets the debug flag.
     *
     * @param debugMode the flag
     * @apiNote Nothing in this edition reads the flag.
     */
    public void setDebugMode(boolean debugMode) {
        this.debugMode = debugMode;
    }
    
    
    
    

}
