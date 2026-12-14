package deepnetts.util;

import java.util.concurrent.Callable;
import java.util.function.IntConsumer;

/**
 * A task that calls an {@link IntConsumer} for each index of a range,
 * one index at a time.
 *
 * @since 4.0.0
 */
public final class CallableIntConsumer implements Callable<Void> {
        private final int from, to;
        private final IntConsumer func;
        
        /**
         * Creates a task.
         *
         * @param from the first index
         * @param to one past the last index
         * @param func the action to call for each index
         */
        public CallableIntConsumer(int from, int to, final IntConsumer func) {
            this.from = from;
            this.to = to;
            this.func = func;
        }        

        @Override
        public Void call() throws Exception {
            for (int cellIdx = from; cellIdx < to; cellIdx++) {
                func.accept(cellIdx);
//                if (Thread.interrupted()) {
//                    throw new InterruptedException();
//                }                
            }
                        
            return null;
        }    
}
