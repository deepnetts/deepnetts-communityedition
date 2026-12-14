package deepnetts.data;

/**
 * A step that changes data in place before it is used, such as scaling.
 *
 * @param <T> the type of data the step changes
 * @see <a href="https://www.deepnetts.com/cookbook/glossary/#preprocessing">Glossary: preprocessing</a>
 * @since 4.0.0
 */
public interface Preprocessing<T> {
        /**
         * Applies this step to the given data, changing it in place.
         *
         * @param input the data to change
         */
        public void apply(T input);
}
