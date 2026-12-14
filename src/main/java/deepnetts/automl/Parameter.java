package deepnetts.automl;

import java.util.List;
import java.util.Objects;

/**
 * A hyperparameter name with the values to try.
 *
 * @param <T> the type of the values
 * @since 4.0.0
 */
public final class Parameter<T> {
    
    /**
     * Name of this parameter
     */
    private final String name;
    
    /**
     * List of all possible values for this parameter
     */
    private final List<T> values; 
    // range of parameters is always pre generated as listof possible values

    
    /**
     * Creates a parameter. The list is used as it is, not copied.
     *
     * @param name the name
     * @param values the values to try
     */
    public Parameter(String name, List<T> values) {
        this.name = name;
        this.values = values;
    }
    
 
    /**
     * Returns the name.
     *
     * @return the name
     */
    public String getName() {
        return name; 
    }
    
    /**
     * Returns the values to try.
     *
     * @return the values
     */
    public List<T> getValues() {
        return values;
    }
    
    /**
     * Returns the first value; used when the parameter holds one value.
     *
     * @return the first value
     * @throws IndexOutOfBoundsException if there are no values
     */
    public T getValue() {
        return values.get(0);
    }
        
    @Override
    public int hashCode() {
        int hash = 7;
        hash = 73 * hash + Objects.hashCode(this.name);
        hash = 73 * hash + Objects.hashCode(this.values);
        return hash;
    }

    @Override
    public boolean equals(Object obj) {
        if (this == obj) {
            return true;
        }
        if (obj == null) {
            return false;
        }
        if (getClass() != obj.getClass()) {
            return false;
        }
        final Parameter<?> other = (Parameter<?>) obj;
        if (!Objects.equals(this.name, other.name)) {
            return false;
        }
        if (!Objects.equals(this.values, other.values)) {
            return false;
        }
        return true;
    }

    /**
     * Returns the name and the first value, for example
     * {@code "learningRate:0.01"}.
     *
     * @return the name and the first value
     */
    @Override
    public String toString() {
        return name + ":" + values.get(0);
    }    
    
}