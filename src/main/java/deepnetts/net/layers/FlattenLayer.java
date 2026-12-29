package deepnetts.net.layers;

import deepnetts.core.DeepNetts;
import deepnetts.net.layers.activation.ActivationType;
import deepnetts.net.train.opt.OptimizerType;
import deepnetts.tensor.Tensor1D;
import deepnetts.tensor.Tensor2D;
import deepnetts.tensor.Tensor3D;
import deepnetts.tensor.Tensor4D;
import deepnetts.tensor.TensorBase;
import deepnetts.util.CallableRangeConsumer;
import deepnetts.util.DeepNettsThreadPool;
import java.util.ArrayList;
import java.util.concurrent.Callable;

/**
 * Turns the feature maps of a convolutional or max pooling layer into a
 * vector, so that a fully connected layer can follow.
 * {@link deepnetts.net.ConvolutionalNetwork ConvolutionalNetwork} adds one
 * automatically before the first fully connected layer.
 *
 * <p>The values are ordered by position, with all channels of a position
 * next to each other: element {@code (ch, row, col)} goes to index
 * {@code (row * cols + col) * depth + ch}. In batch mode, the output is a
 * {@code Tensor2D} with one column per sample.
 *
 * <p>In the backward pass, this layer computes its deltas from the weights
 * and deltas of the next layer, in the same order.
 *
 * @implNote Batch mode is not supported in a network that uses more than one
 * thread: creating or loading the network fails with a
 * {@code ClassCastException}. Call
 * {@link deepnetts.core.DeepNetts#setMaxThreads(int) setMaxThreads(1)} first.
 *
 * @since 4.0.0
 */
public class FlattenLayer extends AbstractLayer<TensorBase, TensorBase, TensorBase> {

    private transient boolean multithreaded = false;

    /**
     * Creates a flatten layer. Its size is set by {@link #init()}.
     */
    public FlattenLayer() {
        super(ActivationType.LINEAR);
    }

    /**
     * Sets the size of this layer to the number of values in one sample of the
     * previous layer's outputs, and creates the outputs and deltas.
     */
    @Override
    public void init() {
        inputs = prevLayer.getOutputs();

        if (inputs instanceof Tensor3D) { // non batch mode
            int prevSize = prevLayer.getOutputs().numElements();
            batchSize = 1;
            this.width = prevSize;
            this.outputs = new Tensor1D(prevSize);
            this.deltas = new Tensor1D(prevSize);
        } else if (inputs instanceof Tensor4D) { // batch mode
            batchMode = true;
            batchSize = ((Tensor4D) inputs).fourthDim(); 
            int prevSize = prevLayer.getOutputs().numElements() / batchSize;
            this.width = prevSize;
            this.outputs = new Tensor2D(prevSize, batchSize);
            this.deltas = new Tensor2D(prevSize, batchSize);
        }

        initTransientFields();
    }
    
    /**
     * Chooses the single-threaded or multithreaded implementation, depending on
     * {@link deepnetts.core.DeepNetts#getMaxThreads()} and on batch mode.
     */
    @Override
    public void initTransientFields() {
        numThreads = DeepNetts.getInstance().getMaxThreads();
         multithreaded = (numThreads > 1);
         
        if (DeepNetts.getInstance().useCuda()) {
        //    forwardImpl = AcceleratorService.defaultProvider().createFlattenForwardAcc(cudaHandles, this);// new FlattenForwardCuda(cudaHandles, this);
          //  backwardImpl = AcceleratorService.defaultProvider().createFlattenBackwardAcc(cudaHandles, this); // new FlattenBackwardCuda(cudaHandles, this);        
        } else if (!multithreaded) { // single threaded
            if (!batchMode) { // inputs instanceof Tensor1D
                forwardImpl = new SingleThreadedForward(); // default forward
                backwardImpl = new SingleThreadedBackward();
            } else if (batchMode) {
                forwardImpl = new SingleThreadedForwardBatch();
                backwardImpl = new SingleThreadedBackwardBatch();
            }
        } else { // multithreaded
                forwardImpl = new MultiThreadedForward();
                backwardImpl = new SingleThreadedBackward(); 
            // TODO: batch varijantu
//            if (!batchMode) { 
//                forward = new MultiThreadedForward();
//                backward = new MultiThreadedBackward(); 
//            } else {
//                throw new RuntimeException("Not implemented");
//            }
        }
    }    

    /**
     * Copies the previous layer's outputs into the outputs of this layer, in
     * the order described in the class description.
     */
    @Override
    public void forward() {
        // just copy all outputs from the previous layer to tensor with flatten shape
    /*        
    for(r : rows) # 0..4
        for(c : cols)   #  0..6
            for(ch : depth) # 0..2
                idx = r * cols * depth + c * depth + ch
                flatten[idx] = tensor[0, r, c, ch]   // ovo je layout      
             */

        forwardImpl.forward();

    }

    /**
     * Computes the deltas of this layer from the weights and deltas of the
     * next layer.
     */
    @Override
    public void backward() {
        // prenesi weighted deltas iz sledeceg fc layer-a
        // ovo isto da se paralelizuje
        backwardImpl.backward();
    }

    /**
     * Does nothing: this layer has no weights to optimize.
     * 
     * @param optType ignored
     */
    @Override
    public void setOptimizerType(OptimizerType optType) {
        // does nothing here
    }

    /**
     * Does nothing: this layer has no weights.
     */
    @Override
    public void applyWeightChanges() {
        // does nothing - no weights
    }

    /**
     * Returns a description of this layer, such as
     * {@code Flatten Layer { width:1568 }}.
     * 
     * @return a description of this layer
     */
    @Override
    public String toString() {
        return "Flatten Layer { width:" + width + " }";
    }

    private class SingleThreadedForward implements Forward {

        @Override
        public void forward() {
            Tensor3D prevOut = (Tensor3D) prevLayer.getOutputs();
            final int prevOutCols = prevOut.cols();
            final int prevOutDepth = prevOut.depth();
            Tensor1D outputs1D = (Tensor1D) outputs;

            for (int row = 0; row < prevOut.rows(); row++) {
                for (int col = 0; col < prevOut.cols(); col++) {
                    for (int ch = 0; ch < prevOut.depth(); ch++) {
                        final int idx = row * prevOutCols * prevOutDepth + col * prevOutDepth + ch;
                        outputs1D.set(prevOut.get(ch, row, col), idx);
                    }
                }
            }
        }
    }
    
    private class MultiThreadedForward implements Forward {
        private final transient ArrayList<Callable<Void>> forwardTasks;
        private final Tensor3D prevOut;
        private final Tensor1D outputs1D;

        public MultiThreadedForward() {          
          prevOut = (Tensor3D) prevLayer.getOutputs();
          outputs1D = (Tensor1D) outputs;               
          
          forwardTasks = new ArrayList<>();
          int[] cellsPerThread = DeepNettsThreadPool.calculateCellsPerThread(width, numThreads);
          int from = 0, to = 0;
          

                for (int i = 0; i < numThreads; i++) {
                    from = to;
                    to = from + cellsPerThread[i];

                    CallableRangeConsumer ftask = new CallableRangeConsumer(from, to, this::forwardForRange); // forwardForCellRange
                    forwardTasks.add(ftask);
                }                                
        }

        @Override
        public void forward() {
            try {
                threadPool.run(forwardTasks);
            } catch (InterruptedException ex) {
             //   LOG.warning(ex.getMessage());
            }
        }
        
        private void forwardForRange(final int from, final int to) {
            final int prevOutCols = prevOut.cols();
            final int prevOutDepth = prevOut.depth();
            
            //for (int row = 0; row < prevOut.rows(); row++) {
            for (int row = from; row < to; row++) {
                for (int col = 0; col < prevOut.cols(); col++) {
                    for (int ch = 0; ch < prevOut.depth(); ch++) {
                        final int idx = row * prevOutCols * prevOutDepth + col * prevOutDepth + ch;
                        outputs1D.set(prevOut.get(ch, row, col), idx);
                    }
                }
            }            
        }
    }   
    
    // za ovo ni nemamo test ali izgenerisi od single threaded backwarda od flattena neki mnist ili sl
    private class MultiThreadedBackward implements Backward {
        private final transient ArrayList<Callable<Void>> backwardTasks;

        public MultiThreadedBackward() {
            this.backwardTasks =  new ArrayList<>();
            
          int[] cellsPerThread = DeepNettsThreadPool.calculateCellsPerThread(width, numThreads);
          int from = 0, to = 0;
          

                for (int i = 0; i < numThreads; i++) {
                    from = to;
                    to = from + cellsPerThread[i];

                    CallableRangeConsumer btask = new CallableRangeConsumer(from, to, this::backwardForRange); // forwardForCellRange
                    backwardTasks.add(btask);
                }               
        }
        
        
        
        @Override
        public void backward() {
            deltas.fill(0);
            try {
                threadPool.run(backwardTasks);
            } catch (InterruptedException ex) {
               // LOG.warning(ex.getMessage());
            }
        }

        private void backwardForRange(int from, int to) {
             final TensorBase nextLayerWeights = nextLayer.weights;
            final Tensor2D nextLayerWeights2D = (Tensor2D) nextLayerWeights;

            final Tensor1D nextLayerDeltas = (Tensor1D) nextLayer.deltas;
            //for (int deltaIdx = 0; deltaIdx < deltas.numElements(); deltaIdx++) {   // for every unit/delta in this layer
            for (int deltaIdx = from; deltaIdx < to; deltaIdx++) {   // for every unit/delta in this layer
                for (int ndIdx = 0; ndIdx < nextLayerDeltas.numElements(); ndIdx++) { // iterate all deltas from next layer
                    final float weightedDelta = nextLayerDeltas.get(ndIdx) * nextLayerWeights2D.get(ndIdx, deltaIdx); // propagate weighted deltas from next layer
                    ((Tensor1D) deltas).add(weightedDelta, deltaIdx); // calculate weighted sum of deltas from the next layer
                }
            } // end sum weighted deltas from next layer       
        }
    }    

    private class SingleThreadedBackward implements Backward {

        @Override
        public void backward() {
            final TensorBase nextLayerWeights = nextLayer.weights;
            final Tensor2D nextLayerWeights2D = (Tensor2D) nextLayerWeights;

            final Tensor1D nextLayerDeltas = (Tensor1D) nextLayer.deltas;
            deltas.fill(0);
            for (int deltaIdx = 0; deltaIdx < deltas.numElements(); deltaIdx++) {   // for every unit/delta in this layer
                for (int ndIdx = 0; ndIdx < nextLayerDeltas.numElements(); ndIdx++) { // iterate all deltas from next layer
                    final float weightedDelta = nextLayerDeltas.get(ndIdx) * nextLayerWeights2D.get(ndIdx, deltaIdx); // propagate weighted deltas from next layer
                    ((Tensor1D) deltas).add(weightedDelta, deltaIdx); // calculate weighted sum of deltas from the next layer
                }
            } // end sum weighted deltas from next layer       
        }
    }

    private class SingleThreadedForwardBatch implements Forward {

        @Override
        public void forward() {
            Tensor4D prevOut = (Tensor4D) prevLayer.getOutputs();
            final int prevOutCols = prevOut.cols();
            final int prevOutDepth = prevOut.depth();

            // batch mode impl here - isto kao i ovo gore samo ubaci jos jedan for za batch
            Tensor2D outputs2D = (Tensor2D) outputs;
            for (int batchIdx = 0; batchIdx < batchSize; batchIdx++) {
                for (int row = 0; row < prevOut.rows(); row++) {
                    for (int col = 0; col < prevOut.cols(); col++) {
                        for (int ch = 0; ch < prevOut.depth(); ch++) {
                            final int idx = row * prevOutCols * prevOutDepth + col * prevOutDepth + ch;
                            outputs2D.set(prevOut.get(batchIdx, ch, row, col), idx, batchIdx);
                        }
                    }
                }
            }
        }
    }

    private class SingleThreadedBackwardBatch implements Backward {

        @Override
        public void backward() {
            final TensorBase nextLayerWeights = nextLayer.weights;
            final Tensor2D nextLayerWeights2D = (Tensor2D) nextLayerWeights;

            final Tensor2D nextLayerDeltas = (Tensor2D) nextLayer.deltas;
            final Tensor2D deltas2d = (Tensor2D) deltas;

            deltas.fill(0);
            for (int batchIdx = 0; batchIdx < batchSize; batchIdx++) {
                for (int deltaIdx = 0; deltaIdx < deltas2d.rows(); deltaIdx++) {   // for every unit/delta in this layer
                    for (int ndIdx = 0; ndIdx < nextLayerDeltas.rows(); ndIdx++) { // iterate all deltas from next layer
                        final float weightedDelta = nextLayerDeltas.get(ndIdx, batchIdx) * nextLayerWeights2D.get(ndIdx, deltaIdx); // propagate weighted deltas from next layer
                        deltas2d.add(weightedDelta, deltaIdx, batchIdx); // calculate weighted sum of deltas from the next layer
                    }
                } // end sum weighted deltas from next layer         
            }
        }
    }
}
