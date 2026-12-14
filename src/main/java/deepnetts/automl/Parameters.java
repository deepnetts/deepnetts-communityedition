package deepnetts.automl;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedList;
import java.util.List;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;

/**
 * The hyperparameters to search, and the names that
 * {@link FeedForwardNetworkFactory} understands.
 *
 * <p>Holds one {@link Parameter} per name. {@link #createSearchSpace()}
 * turns them into every combination of their values. You normally fill it
 * through {@link HyperParameterSearch}.
 *
 * @since 4.0.0
 */
public final class Parameters  {
          
    /**
     * Mapping of param name to Parameter instance which contains all possible
     * values.
     */
    private final HashMap<String, Parameter<?>> parametersMap = new HashMap<>(); // ovde kombinatorika koristi listu vrednosti
    
    private List<ParameterCombination> searchSpace; // list of all possible parameters and corresponding values (search grid)
    
    
    /**
     * Creates an empty set of parameters.
     */
    public Parameters() {        
    }
    
    /**
     * Sets the values to try for a name, replacing earlier values.
     *
     * @param <T> the type of the values
     * @param name the name
     * @param values the values
     * @return these parameters
     */
    public <T> Parameters add(String name, T... values) {        
        Parameter<T> param = new Parameter(name, Arrays.asList(values));
        parametersMap.put(name, param);
        return this;
    }          
    
    /**
     * Sets the values to try for a name, replacing earlier values.
     *
     * @param <T> the type of the values
     * @param name the name
     * @param values the values
     * @return these parameters
     */
    public <T> Parameters add(String name, List<T> values) {        
        Parameter<T> param = new Parameter(name, values);
        parametersMap.put(name, param);
        return this;
    }         

    /**
     * Adds a parameter, replacing one with the same name.
     *
     * @param param the parameter
     * @return these parameters
     */
    public Parameters add(Parameter param) {
        parametersMap.put(param.getName(), param);
        return this;
    }              
    
    /**
     * Returns the parameter with the given name.
     *
     * @param name the name
     * @return the parameter, or {@code null} if there is none
     */
    public Parameter<?> get(String name) {
        return parametersMap.get(name);
    }      
     
    // get a list ofparameters names 
    /**
     * Returns the parameter names.
     *
     * @return the names, as a live view
     */
    public Set<String> names() {
        return parametersMap.keySet();
    }
    
    // get list of parameters
    /**
     * Returns the parameters.
     *
     * @return the parameters, as a live view
     */
    public Collection<Parameter<?>> values() {
        return parametersMap.values();
    }    

    @Override
    public String toString() {
        return "Parameters{" + "parametersMap=" + parametersMap + '}';
    }
    
    
    
    /**
     * Returns every combination of the parameter values.
     *
     * <p>Example: {@code hiddenLayers} {1, 2}, {@code hiddenLayer_1} {4, 8}
     * and {@code hiddenLayer_2} {3} give 6 combinations. Each
     * {@code hiddenLayer_k} with k greater than {@code hiddenLayers} is then
     * removed, and duplicates are dropped, which leaves 4.
     *
     * @return the combinations; empty if there are no parameters
     * @implNote The order of the combinations is not specified. A parameter
     *           with no values removes the combinations built so far
     *. Dropping duplicates takes time proportional to
     *           n<sup>3</sup> for n combinations.
     */
    public List<ParameterCombination> createSearchSpace() {
        searchSpace = new LinkedList<>();   // list that will contain all possible combinations of parameters in parametersMap
        for (Parameter<?> param : parametersMap.values()) { // iterate all parameters
            // pre ovoga proveri uslov za ubacivanje parametra u listu ovde?
            searchSpace = generateCombinations(param);
        }        
        removeHiddenLayersHack(); // umesto ovoga dodaj klase na kombinacije, da hiddenLayers_x dodaje samo gde treba, koliko treba
        return searchSpace;
    }
    
    
    /**
     * Recursive generation of combinations of values.
     * 
     * @param allCombinations Collections in which all parameter combinations
     *        are added
     * @paramparamvalues
     * @return 
     */
    private List<ParameterCombination> generateCombinations(Parameter<?>  param) { 
         
        // aha, u prvom prolazu kreira po jednu kombinaciju za svaku vrednost prvog parametra koji uzme
        if (searchSpace.isEmpty()) { // this is a first combination
            for (Object value : param.getValues()) { // iteriraj sve moguce vrednosti tekuceg parametra
                ParameterCombination pc = new ParameterCombination();  // kreiraj novu kombinaciju parametara
                pc.addParameter(param.getName(), value);               // dodaj u tu kombinaciju tekucu vrednost parametra  
                searchSpace.add(pc);                               // dodaj kombinaciju u listu kombinacija -- ali ovo ne bi trebalo za svaku vrednost!?
            }       
            return searchSpace;
        } else { // u svakom sledecem pozivu posle prvog vec ima prethodne kombinacije                 
            List<ParameterCombination> newCombinations = new LinkedList<>();      // nova lista kombinacija koja zamenjuje prethpodnu
            for (ParameterCombination comb : searchSpace) {                   // na svaku postojecu kombinaciju kombinaciju parametara
                for (Object value : param.getValues()) {                          // dodaj sve moguce vrednosti tekuceg parametra
                    ParameterCombination newComb = new ParameterCombination(comb.parameters);   // napravi novu kombinaciju tako sto uzmes sve parametre iz tekuce kombinacije
                    // newComb multiplicira i dopunjuje prethodne kombinacije sa tekucim parametrom i svim vrednostima
                   newComb.addParameter(param.getName(), value); 
                    newCombinations.add(newComb);                                               // i tu novu kombinaciju dodaj u listu novih kombinacija koju cu ispod da vratim kao rezultat
                }
            }

            return newCombinations; // ovo zamenjuje allCombinations i zato comb ne mora da se izbacuje
        }
    }

    /**
     * Returns the first value of a parameter as an {@code int}.
     *
     * @param name the name
     * @return the first value
     * @throws NullPointerException if there is no such parameter
     * @throws NumberFormatException if the value is not an integer
     */
    public int getInt(String name) {
        return  Integer.parseInt(parametersMap.get(name).getValue().toString());
    }       

    private void removeHiddenLayersHack() {
        Iterator<ParameterCombination> pcIter = searchSpace.iterator();
        while(pcIter.hasNext()) {
            ParameterCombination pc = pcIter.next();
            List<Parameter> parameters= pc.getParameters();
            Integer hiddenLayers=0;
            for(Parameter p: parameters) {
                if (p.getName().equals("hiddenLayers")) {
                    hiddenLayers = (Integer)p.getValue();                    
                }
            }
            
            Iterator<Parameter> iter = parameters.iterator();
            while(iter.hasNext()) {
                Parameter param = iter.next();
                String paramName = param.getName();
                    if (paramName.startsWith("hiddenLayer_")) {
                            int layerIdx = Integer.parseInt(paramName.substring(paramName.indexOf("_")+1));
                            if (layerIdx > hiddenLayers) {
                                iter.remove();                               
                            }
                    }
            }        
        }
        
        for(int i = 0; i< searchSpace.size(); i++) {
            ParameterCombination pc = searchSpace.get(i);
            for(int j = i+1; j< searchSpace.size(); j++) {
                if (searchSpace.get(i)!=null && searchSpace.get(i).equals(searchSpace.get(j))) {
                    searchSpace.set(j, null);
                }
            }
        }
        
        pcIter = searchSpace.iterator();
        while(pcIter.hasNext()) {
            ParameterCombination pc = pcIter.next();
            if (pc == null) {
                pcIter.remove();
            }
        }

    }
    
    /**
     * One combination: one value for each parameter.
     */
    public final static class ParameterCombination {
        private final List<Parameter> parameters = new ArrayList<>();

        /**
         * Creates an empty combination.
         */
        public ParameterCombination() {
        }

        /**
         * Creates a combination with the given parameters.
         *
         * @param copyValues the parameters, copied into the new combination
         */
        public ParameterCombination(List<Parameter> copyValues) {
            parameters.addAll(copyValues);
        }
        
        /**
         * 
         * @param <T> parameter value type
         * @param name name of this parameter
         * @param val value of this parameter
         */
        <T> void addParameter(String name, T val) {
            parameters.add(new Parameter(name, Arrays.asList(val)));
        }      

        /**
         * Returns the parameters, each with one value.
         *
         * @return the live list of parameters
         */
        public List<Parameter> getParameters() {
            return parameters;
        }
                        
        /**
         * Returns the combination as properties: each name with its value as
         * a string.
         *
         * @return new properties
         */
        public Properties getAsProperties() {
            Properties prop = new Properties();
            for(Parameter p : parameters) {
                prop.setProperty(p.getName(), p.getValue().toString());
            }
            
            return prop;
        }        
                
        @Override
        public String toString() {
            return parameters.toString();
        }

        @Override
        public int hashCode() {
            int hash = 5;
            hash = 37 * hash + Objects.hashCode(this.parameters);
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
            final ParameterCombination other = (ParameterCombination) obj;
            return Objects.equals(this.parameters, other.parameters);
        }
        
        
        
    }    
    
      
    // oe stavi u neku klasu tipa  BackpropConstants. Imam nesto slicno u visrecu
    /**
     * Name of the optimizer, for example {@code "adam"} or
     * {@code "momentum"}. The value is {@code "optimization"}.
     */
    public static final String OPTIMIZER = "optimization";
    /**
     * Name {@code "hiddenNeurons"}.
     *
     * @implNote Not read by {@link FeedForwardNetworkFactory}; use
     *           {@code "hiddenLayer_1"}, {@code "hiddenLayer_2"}, ....
     */
    public static final String HIDDEN_NEURONS = "hiddenNeurons";
    /**
     * Name of the number of hidden layers. Each layer k then needs a width
     * under the name {@code "hiddenLayer_k"}, starting at 1.
     *
     * <p>Use an {@code Integer} value.
     */
    public static final String HIDDEN_LAYERS = "hiddenLayers"; // number of hidden layers
    /**
     * Name {@code "hiddenActivation"}.
     *
     * @implNote Not read; see {@link FeedForwardNetworkFactory}.
     */
    public static final String HIDDEN_ACTIVATION = "hiddenActivation"; // activation function for hidden layers
    /**
     * Name {@code "outputActivation"}.
     *
     * @implNote Not read; set it with
     *           {@link FeedForwardNetworkFactory#setOutputActivation}.
     */
    public static final String OUTPUT_ACTIVATION = "outputActivation"; // activation function for hidden layers
    /**
     * Name of the <a href="https://www.deepnetts.com/cookbook/glossary/#learning-rate">learning rate</a>.
     */
    public static final String LEARNING_RATE = "learningRate";
    /**
     * Name of the momentum. Used only with the optimizer
     * {@code "momentum"}.
     */
    public static final String MOMENTUM = "momentum";
    /**
     * Name of the stop error: training stops when the loss falls below it.
     */
    public static final String MAX_ERROR = "maxError";
    /**
     * Name {@code "stopError"}.
     *
     * @implNote Not read; use {@link #MAX_ERROR}.
     */
    public static final String STOP_ERROR = "stopError";
    /**
     * Name {@code "maxEpochs"}.
     *
     * @implNote Not read; use {@link #STOP_EPOCHS}.
     */
    public static final String MAX_EPOCHS = "maxEpochs";
    /**
     * Name of the maximum number of <a href="https://www.deepnetts.com/cookbook/glossary/#epoch">epochs</a>.
     */
    public static final String STOP_EPOCHS = "stopEpochs";
    /**
     * Name {@code "inputs"}.
     *
     * @implNote Not read; set it with
     *           {@link FeedForwardNetworkFactory#setNumInputs}.
     */
    public static final String INPUTS = "inputs";
    /**
     * Name {@code "outputs"}.
     *
     * @implNote Not read; set it with
     *           {@link FeedForwardNetworkFactory#setNumOutputs}.
     */
    public static final String OUTPUTS = "outputs";             
}
