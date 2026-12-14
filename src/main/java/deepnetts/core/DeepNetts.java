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
 * <p>The setting that matters most is the number of threads. Its default
 * is the number of processors / 2 - 1, at least 1 (so 1 on a 4-thread
 * machine, 3 on an 8-thread one). Set it <b>before</b> you create or load
 * a network: a network takes its thread pool when it is created.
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
    private int maxThreads;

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

        maxThreads = DeepNettsThreadPool.getMaxThreadsNum();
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
     *           threads.
     */
    public void setUseVectorAPI(boolean useVectorAPI) {
        this.useVectorAPI = useVectorAPI;
        prop.setProperty("useVectorAPI", String.valueOf(useVectorAPI));
        setMaxThreads(1);// vector api is only for single threaded
    }

    /**
     * Sets the number of threads that networks created from now on use.
     *
     * @param maxThreads the number of threads; 1 turns multithreading off
     * @throws IllegalArgumentException if {@code maxThreads} is less than 1
     * @implNote A network created with 1 thread and trained in batches after
     *           the setting was raised fails with
     *           {@code NullPointerException}, because it has no thread pool.
     */
    public void setMaxThreads(int maxThreads) {
        if (maxThreads < 1) {
            throw new IllegalArgumentException("Max threads must be greater than zero!");
        }
        this.maxThreads = maxThreads;
        // getMaxThreadsNum
    }

    /**
     * Returns the number of threads for new networks.
     *
     * @return the number of threads
     */
    public int getMaxThreads() {
        return maxThreads;
    }

    /**
     * Returns whether more than one thread is used.
     *
     * @return {@code true} if the number of threads is greater than 1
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
