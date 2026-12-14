package deepnetts.util;

import java.util.Properties;

/**
 * Properties with getters that convert the string value to a number or
 * a boolean, and getters for arrays stored as objects.
 *
 * <pre>{@code
 * TypedProperties tp = new TypedProperties(props);
 * int width = tp.getInt("imageWidth");
 * }</pre>
 *
 * @since 4.0.0
 */
public class TypedProperties extends Properties {
        
   /**
    * Creates a copy of the given properties.
    *
    * @param prop the properties; their default values are not copied
    */
   public TypedProperties(Properties prop) {
       
       for (Object key : prop.keySet()) {
            this.put(key, prop.get(key));
       }
   } 
    
    /**
     * Returns a property as an {@code int}.
     *
     * @param key the name
     * @return the value
     * @throws NumberFormatException if the property is missing or not an
     *         integer
     */
    public int getInt(String key) {
        return Integer.parseInt(getProperty(key));
    }

    /**
     * Returns a property that holds an {@code int[]} object, such as
     * {@code "hiddenLayersArr"} in {@link deepnetts.automl}.
     *
     * @param key the name
     * @return the array, or {@code null} if missing
     * @throws ClassCastException if the value is not an {@code int[]}
     */
    public int[] getIntArray(String key) {
        return (int[])get(key);
    }
    
    /**
     * Returns a property as a {@code float}.
     *
     * @param key the name
     * @return the value
     * @throws NullPointerException if the property is missing
     * @throws NumberFormatException if the value is not a number
     */
    public float getFloat(String key) {
        return Float.parseFloat(getProperty(key));
    }
    
    /**
     * Returns a property that holds a {@code Float[]} object.
     *
     * @param key the name
     * @return the array, or {@code null} if missing
     * @throws ClassCastException if the value is not a {@code Float[]}
     */
    public Float[] getFloatArray(String key) {
        return (Float[])get(key);
    }    
    
    /**
     * Returns a property as a {@code double}.
     *
     * @param key the name
     * @return the value
     * @throws NullPointerException if the property is missing
     * @throws NumberFormatException if the value is not a number
     */
    public double getDouble(String key) {
        return Double.parseDouble(getProperty(key));
    }    
    
    /**
     * Returns a property that holds a {@code Double[]} object.
     *
     * @param key the name
     * @return the array, or {@code null} if missing
     * @throws ClassCastException if the value is not a {@code Double[]}
     */
    public Double[] getDoubleArray(String key) {
        return (Double[])get(key);
    }       

    /**
     * Returns a property as a {@code boolean}.
     *
     * @param key the name
     * @return {@code true} if the value is "true", ignoring case; otherwise
     *         {@code false}, also when the property is missing
     */
    public boolean getBoolean(String key) {
        return Boolean.parseBoolean(getProperty(key));
    }    
    
    /**
     * Returns a property as a string.
     *
     * @param key the name
     * @return the value, or {@code null} if missing or not a string
     */
    public String getString(String key) {
        return getProperty(key);
    }    
}
