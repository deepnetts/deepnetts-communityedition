package deepnetts.util;

/**
 * An action on a range of indexes, from inclusive to exclusive: one
 * thread's share of a layer's work.
 *
 * @since 4.0.0
 */
@FunctionalInterface
public interface RangeConsumer {
        /**
         * Performs the action on the indexes {@code from} to {@code to - 1}.
         *
         * @param from the first index
         * @param to one past the last index
         */
        void accept(int from, int to);
}
