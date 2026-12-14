package deepnetts.util;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Class labels with the probability a classifier gave each one.
 *
 * @since 4.0.0
 */
public final class LabelProbabilities {
    private final Map<String, Float> map; // ovo je za sve moguce klase direktno sa izlaza mreze

    /**
     * Creates the result. The map is used as it is, not copied.
     *
     * @param map the probability of each label
     */
    public LabelProbabilities(Map<String, Float> map) {
        this.map = map;
    }
          
    /**
     * Returns the probability of a label.
     *
     * @param label the label
     * @return the probability, or {@code null} for an unknown label
     */
    public Float getProbabilityOf(String label) {
        return map.get(label);
    }
    
    /**
     * Returns the labels, in no particular order.
     *
     * @return a new list
     */
    public List<String> getLabels() {
        return new ArrayList<>(map.keySet());
    }

    
    // bilo bi dobro i da ih sortira  
    
//    public Map<String, Float> getTop3() {
//        SortedSet<Float> values = new TreeSet<>(map.values());
//        return null;
//    }
//    
//    public Map<String, Float>  getTop5() {
//        return null;
//    }
//    
//    public Map<String, Float>  getTopK(int k) {
//        return null;
//    }
    
    @Override
    public String toString() {
        return map.toString();
    }
}
