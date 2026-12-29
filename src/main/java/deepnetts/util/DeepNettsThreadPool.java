package deepnetts.util;

import deepnetts.core.DeepNetts;
import java.util.Collection;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/**
 * A fixed-size thread pool that a network shares with its layers.
 *
 * <p>A network creates one when it uses more than one thread: when
 * {@link deepnetts.core.DeepNetts#setMaxThreads(int)} was called with more than
 * 1, or, without that call, when the network has a large layer.
 *
 * @implNote Exceptions thrown by tasks run with {@link #run(Collection)}
 *           are lost. The threads are daemon threads, so they do not
 *           keep the JVM running: when the program ends, tasks that are
 *           still running are cut off.
 * @since 4.0.0
 */
public class DeepNettsThreadPool {

    private ExecutorService es;
    private int threadNum;
    private int maxThreadNum;
    
    /**
     * Creates a pool with {@link deepnetts.core.DeepNetts#getMaxThreads()}
     * threads, which is 1 if the number was not set.
     */
    public DeepNettsThreadPool() {
        maxThreadNum = DeepNetts.getInstance().getMaxThreads();//getMaxThreadsNum();
        threadNum = maxThreadNum;
        es = Executors.newFixedThreadPool(threadNum, DeepNettsThreadPool::daemonThread);
    }
    
    /**
     * Creates a pool with the given number of threads.
     *
     * @param threadNum the number of threads; must be positive
     * @throws IllegalArgumentException if {@code threadNum} is less than 1
     */
    public DeepNettsThreadPool(int threadNum) {
        this.threadNum = threadNum;
        es = Executors.newFixedThreadPool(threadNum, DeepNettsThreadPool::daemonThread);
    }    
    
    
    // posto ovaj radi sa invokeAll, moze da se koristi umesto one zavrzaleme sa cyclic barriers verovatno - istestiraj
    /**
     * Runs the tasks and waits until all of them have finished.
     *
     * @param tasks the tasks
     * @throws InterruptedException if the waiting thread is interrupted
     * @implNote The results are not checked, so an exception thrown by a task
     *           is lost.
     */
    public void run(Collection<Callable<Void>> tasks) throws InterruptedException {
         es.invokeAll(tasks);
    }
           
    /**
     * Starts a task and returns at once.
     *
     * @param task the task
     * @return the task's future; call {@code get()} on it to wait and to see
     *         an exception
     */
    public Future<?> submit(Callable<?> task) {
        return es.submit(task);
    }

    /**
     * Starts a task and returns at once.
     *
     * @param task the task
     * @apiNote The future is dropped, so there is no way to wait for the task
     *          or to see its exception.
     */
    public void run(Runnable task) {      
        es.submit(task);
    }
    
    // maintain a list of running trainings  and allow shitdown only when trainings are unsubscribed
    /**
     * Lets running tasks finish, then stops the threads. No new tasks are
     * accepted.
     */
    public void shutdown() {
        es.shutdown();
    }
    
    /**
     * Stops the threads at once, interrupting running tasks.
     */
    public void shutdownNow() {
        es.shutdownNow();
    }    

    /**
     * Returns the number of threads.
     *
     * @return the number of threads
     */
    final public int getThreadNum() {
        return threadNum;
    }
    
    /**
     * Replaces the threads with a new pool of the given size.
     *
     * @param threadNum the number of threads; must be positive
     * @implNote The old pool is not shut down, so its threads keep running.
     */
    public void setThreadNum(int threadNum) {
        this.threadNum = threadNum;
        es = Executors.newFixedThreadPool(threadNum, DeepNettsThreadPool::daemonThread); // ne bih smeo ovde da menjam jer sam ih sve inicijalizovao
    }
    
    /**
     * Returns the default number of threads: half the available
     * processors, minus one for the operating system, and at least 1.
     *
     * @return the default number of threads
     */
    public static int getMaxThreadsNum() {

        int threads = Runtime.getRuntime().availableProcessors();

        threads /= 2; // 2 logical processors for 1 core in most hardware architectures
        threads--; // One thread for the OS

        if (threads < 1) {
            threads = 1;
        }

        return threads;
    }       
    
    /**
     * Creates a daemon thread, which does not keep the JVM running.
     *
     * @param task the task that the thread runs
     * @return the new thread, not started
     */
    private static Thread daemonThread(Runnable task) {
        Thread thread = new Thread(task);
        thread.setDaemon(true);
        return thread;
    }

    // make this non static since we allready know num of threads
    /**
     * Splits {@code width} items as evenly as possible across threads; the
     * first threads get one extra item when it doesn't divide evenly.
     *
     * <p>Example: 10 items on 3 threads gives {@code [4, 3, 3]}.
     *
     * @param width the number of items
     * @param threadNum the number of threads; must be positive
     * @return the number of items per thread; some are 0 if there are fewer
     *         items than threads
     * @throws ArithmeticException if {@code threadNum} is 0
     */
    public static int[] calculateCellsPerThread(int width, int threadNum) {
        int[] threads = new int[threadNum];
        int cpt = width / threadNum;
        
        for(int i=0; i<threadNum; i++) {
            threads[i] = cpt;
        }
                        
        if (width % threadNum !=0) {
            int rest = width % threadNum;
            
            for(int i=0; i< rest; i++) {
                threads[i] = threads[i] + 1;
            }
        }
        
        return threads;
    }      

    /**
     * Returns the executor that runs the tasks.
     *
     * @return the executor
     */
    public ExecutorService getExecutorService() {
        return es;
    }
    
    

    
 }