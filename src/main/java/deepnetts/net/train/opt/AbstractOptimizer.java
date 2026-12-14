package deepnetts.net.train.opt;

import deepnetts.net.layers.AbstractLayer;
import deepnetts.tensor.TensorBase;


/**
 * Not used: a planned base class for optimizers. No optimizer extends it,
 * and it does not implement {@link Optimizer}.
 *
 * @since 4.0.0
 */
public abstract class AbstractOptimizer  {

    /**
     * The layer whose weights are optimized.
     */
    protected AbstractLayer layer;
    
    /**
     * The layer's gradients.
     */
    protected TensorBase gradients; // gradients are salculated in layer    
    /**
     * The layer's deltas.
     */
    protected TensorBase deltas;
    /**
     * The outputs of the previous layer.
     */
    protected TensorBase inputs;
    
    // uloga optimizaera je da uzracuna delta weight 

    /**
     * The learning rate.
     */
    protected float learningRate;   // this can also be for each weight!
   
    /**
     * The layer's weight changes.
     */
    protected TensorBase deltaWeights;
    /**
     * The layer's biases (not its bias changes).
     */
    protected TensorBase deltaBiases;

    /**
     * Reads the tensors and learning rate of the given layer.
     * 
     * @param layer the layer to optimize
     */
    public AbstractOptimizer(AbstractLayer layer) {
        this.layer = layer;
        gradients = layer.getGradients();   // sve ove takodje inicijalizuj u konstruktoru
        deltas = layer.getDeltas();
        deltaWeights = layer.getDeltaWeights();
        deltaBiases = layer.getBiases();
        inputs = layer.getPrevlayer().getOutputs();
        learningRate = layer.getLearningRate();        
    }
    
    // ovo treba napraviti tako da na istu osnovu mogu lako da se dodaju optimizeri
    // kako da radi i za 2d i 3d layere
    // ovo je prakticno step 2 iz backward-a
    // FIX: ovo je izgleda nigde i ne koristi!!!
  //  @Override
//    public void optimize() { // layer treba proslediti konstruktru optimizera
//        // iteriraj neurone/delte i ulaze i za svaki ulaz izracunaj promenu tezine
//        for (int deltaRow = 0; deltaRow < deltas.getRows(); deltaRow++) {   // this iterates neurons/deltas
//            for (int inRow = 0; inRow < inputs.getRows(); inRow++) {        // iterate inputs for each neuron
//                final float grad = deltas.get(deltaRow) * inputs.get(inRow); // calculate gradient dE/dw = delta * input_of_the_realated_weight
//                gradients.set(grad, deltaRow, inRow);
//                
//                final float deltaWeight = calculate(grad);
//                deltaWeights.add(deltaWeight, deltaRow, inRow); // accumulate delta weighsts    // add or set?
//            }
//
//            final float deltaBias = calculate(deltas.get(deltaRow));
//            deltaBiases[deltaRow] += deltaBias;
//        }
//    }

    // this method implemenst specific formulas in subclasses
    /**
     * Returns the change for one weight.
     * 
     * @param grad the gradient of the weight
     * @return the change to add to the weight
     */
    public abstract float calculate(final float grad);

}
