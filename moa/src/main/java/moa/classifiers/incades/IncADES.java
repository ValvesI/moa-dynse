package moa.classifiers.incades;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

import com.github.javacliparser.IntOption;
import com.yahoo.labs.samoa.instances.Instance;
import com.yahoo.labs.samoa.instances.Instances;

import moa.capabilities.CapabilitiesHandler;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.Classifier;
import moa.classifiers.MultiClassClassifier;
import moa.classifiers.core.driftdetection.ChangeDetector;
import moa.classifiers.core.driftdetection.RDDM;
import moa.classifiers.lazy.neighboursearch.LinearNNSearch;
import moa.classifiers.lazy.neighboursearch.NearestNeighbourSearch;
import moa.core.Measurement;
import moa.options.ClassOption;

/** Incremental Adaptive Dynamic Ensemble Selection for data streams. */
public class IncADES extends AbstractClassifier implements MultiClassClassifier, CapabilitiesHandler {

    private static final long serialVersionUID = 1L;

    public ClassOption classificationEngineOption = new ClassOption("classificationEngine", 'c',
            "Classification engine used to select the classifier ensemble.",
            ClassificationEngine.class, KnoraEliminate.class.getName());

    public ClassOption pruningEngineOption = new ClassOption("pruningEngine", 'p',
            "Pruning engine used to maintain the classifier pool.",
            PruningEngine.class, AgePruningEngine.class.getName());

    public ClassOption baseClassifierOption = new ClassOption("baseClassifier", 'b',
            "Base classifier to train.", Classifier.class, "trees.HoeffdingTree");

    public IntOption kOption = new IntOption("k", 'k',
            "Number of nearest neighbours used to estimate classifier competence.", 5, 1, Integer.MAX_VALUE);
    public IntOption mOption = new IntOption("m", 'm',
            "Maximum number of instances retained in the dynamic-selection evaluation dataset.",
            250, 1, Integer.MAX_VALUE);
    public IntOption dOption = new IntOption("d", 'd', "Maximum number of classifiers in the pool.",
            25, 1, Integer.MAX_VALUE);
    public IntOption trainSizeOption = new IntOption("trainSize", 'n',
            "Number of instances used to train each new classifier.", 100, 1, Integer.MAX_VALUE);

    private final Random random = new Random();
    private final List<Integer> detectionPoints = new ArrayList<>();
    private final List<Classifier> pool = new ArrayList<>();

    private Instances accuracyEstimationWindow;
    private NearestNeighbourSearch nnSearch;
    private ChangeDetector changeDetector;
    private ClassificationEngine classificationEngine;
    private PruningEngine pruningEngine;
    private int trainingCount;
    private int instancesSeen;
    private int changesDetected;
    private int warningLevel;
    private int numRebuilds;
    private boolean warning;
    private boolean changeDetected;

    @Override
    public String getPurposeString() {
        return "Incremental Adaptive Dynamic Ensemble Selection for data streams.";
    }

    @Override
    public void resetLearningImpl() {
        this.classificationEngine = (ClassificationEngine) getPreparedClassOption(this.classificationEngineOption);
        this.pruningEngine = (PruningEngine) getPreparedClassOption(this.pruningEngineOption);
        this.changeDetector = new RDDM();
        this.accuracyEstimationWindow = null;
        this.nnSearch = null;
        this.pool.clear();
        this.detectionPoints.clear();
        this.trainingCount = 0;
        this.instancesSeen = 0;
        this.changesDetected = 0;
        this.warningLevel = 0;
        this.numRebuilds = 0;
        this.warning = false;
        this.changeDetected = false;
    }

    @Override
    public void trainOnInstanceImpl(Instance instance) {
        initialiseWindow(instance);
        updateDriftDetector(instance);
        addToWindow(instance);

        if (this.changeDetector.getWarningZone() && !this.warning) {
            this.warning = true;
            this.warningLevel = this.instancesSeen;
        }

        if (this.pool.isEmpty() || isChangeDetected()) {
            addNewIncrementalClassifier(instance);
        } else {
            updateIncADES(instance);
        }

        if (this.changeDetected && this.warningLevel != this.instancesSeen) {
            handleDetectedChange();
        }
        if (!this.changeDetector.getWarningZone() && this.warning) {
            this.warning = false;
            this.warningLevel = 0;
        }
        this.trainingCount++;
        this.instancesSeen++;
    }

    @Override
    public double[] getVotesForInstance(Instance instance) {
        if (this.pool.isEmpty()) {
            return randomVote(instance);
        }
        if (this.accuracyEstimationWindow == null || this.accuracyEstimationWindow.numInstances() == 0) {
            return this.pool.get(this.pool.size() - 1).getVotesForInstance(instance);
        }
        try {
            ensureNeighbourSearch();
            int neighbours = Math.min(this.kOption.getValue(), this.accuracyEstimationWindow.numInstances());
            Instances neighbourhood = this.nnSearch.kNearestNeighbours(instance, neighbours);
            return this.classificationEngine.classify(this.pool.toArray(new Classifier[0]), neighbourhood, instance);
        } catch (Exception exception) {
            throw new IllegalStateException("Unable to classify instance with IncADES.", exception);
        }
    }

    private void initialiseWindow(Instance instance) {
        if (this.accuracyEstimationWindow == null) {
            this.accuracyEstimationWindow = new Instances(instance.dataset(), this.mOption.getValue());
        }
    }

    private void updateDriftDetector(Instance instance) {
        if (!this.pool.isEmpty()) {
            this.changeDetector.input(correctlyClassifies(instance) ? 0.0 : 1.0);
        }
    }

    private void addToWindow(Instance instance) {
        this.accuracyEstimationWindow.add(instance);
        if (this.accuracyEstimationWindow.numInstances() > this.mOption.getValue()) {
            this.accuracyEstimationWindow.delete(0);
        }
        rebuildNeighbourSearch();
    }

    private void updateIncADES(Instance instance) {
        if (this.trainingCount >= this.trainSizeOption.getValue()) {
            addNewIncrementalClassifier(instance);
        } else {
            this.pool.get(this.pool.size() - 1).trainOnInstance(instance);
        }
    }

    private void addNewIncrementalClassifier(Instance instance) {
        Classifier classifier = ((Classifier) getPreparedClassOption(this.baseClassifierOption)).copy();
        classifier.resetLearning();
        classifier.trainOnInstance(instance);
        this.pool.add(classifier);
        this.pruningEngine.prune(this.pool, this.accuracyEstimationWindow);
        while (this.pool.size() > this.dOption.getValue()) {
            this.pool.remove(0);
        }
        this.trainingCount = 0;
    }

    private boolean isChangeDetected() {
        if (!this.changeDetector.getChange()) {
            return false;
        }
        this.changeDetected = true;
        return true;
    }

    private void handleDetectedChange() {
        this.changeDetector.resetLearning();
        shrinkAccuracyEstimationWindow();
        this.warning = false;
        this.warningLevel = 0;
        this.changesDetected++;
        this.changeDetected = false;
        this.detectionPoints.add(this.instancesSeen);
        this.trainingCount = 0;
    }

    private void shrinkAccuracyEstimationWindow() {
        int retainedInstances = this.instancesSeen - this.warningLevel;
        if (retainedInstances < 5 || retainedInstances == this.instancesSeen) {
            retainedInstances = 5;
        }
        while (this.accuracyEstimationWindow.numInstances() > retainedInstances) {
            this.accuracyEstimationWindow.delete(0);
        }
        rebuildNeighbourSearch();
    }

    private void ensureNeighbourSearch() {
        if (this.nnSearch == null) {
            rebuildNeighbourSearch();
        }
    }

    private void rebuildNeighbourSearch() {
        try {
            this.nnSearch = new LinearNNSearch();
            this.nnSearch.setInstances(this.accuracyEstimationWindow);
            this.numRebuilds++;
        } catch (Exception exception) {
            throw new IllegalStateException("Unable to rebuild neighbour search.", exception);
        }
    }

    private double[] randomVote(Instance instance) {
        double[] votes = new double[instance.numClasses()];
        votes[this.random.nextInt(votes.length)] = 1.0;
        return votes;
    }

    public int getNumChangesDetected() { return this.changesDetected; }
    public int getNumRebuilds() { return this.numRebuilds; }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return new Measurement[] {
                new Measurement("pool size", this.pool.size()),
                new Measurement("changes detected", this.changesDetected),
                new Measurement("neighbour-search rebuilds", this.numRebuilds)
        };
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        String prefix = new String(new char[indent]).replace('\0', ' ');
        out.append(prefix).append("IncADES\n");
        out.append(prefix).append("  pool size: ").append(this.pool.size()).append('\n');
        out.append(prefix).append("  changes detected: ").append(this.changesDetected).append('\n');
    }

    @Override
    public boolean isRandomizable() { return false; }
}
