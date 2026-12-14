package deepnetts.util;

import java.util.concurrent.Callable;

/**
 * A task that calls a {@link RangeConsumer} once with a fixed range.
 * Layers split their work into one such task per thread and run them in
 * a {@link DeepNettsThreadPool}.
 *
 * @since 4.0.0
 */
public final class CallableRangeConsumer implements Callable<Void> {
        private final int from, to;
        private final RangeConsumer func;
        
        /**
         * Creates a task.
         *
         * @param from the first index
         * @param to one past the last index
         * @param func the action to call with the range
         */
        public CallableRangeConsumer(int from, int to, final RangeConsumer func) {
            this.from = from;
            this.to = to;
            this.func = func;
        }        

        @Override
        public Void call() throws Exception {            
            func.accept(from, to);
            return null;
        }    
}
