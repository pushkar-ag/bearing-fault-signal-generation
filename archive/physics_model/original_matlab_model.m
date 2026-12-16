% ORIGINAL MATLAB MODEL, kept for reference only. Do not use its results: use the Python model in this folder.
% Known faults: (1) it reads the first "*_DE_time" variable in a file, which in 175.mat belongs to record 217;
% (2) menu case 1 (an inner-race record) is simulated as an outer-race fault; (3) the six fitted
% parameters reach the signal through three combinations only, so the fit cannot determine them separately.
% The local file paths were shortened to file names; nothing else was changed below this line.
close all
clear
clc
rng(42);  % Fixed random seed for reproducibility
%% SECTION 1: USER INPUT - SELECT FAULT TYPE AND DATA FILE
%% ===================================================================
fprintf('=== CWRU Bearing Fault Digital Twin ===\n\n');
fprintf('Select Fault Type:\n');
fprintf('  1 - Inner Race Fault: IR014\n');
fprintf('  2 - Inner Race Fault: IR021\n');
fprintf('  3 - Ball Fault\n');
nExample = input('Enter case number: ');
switch nExample
    case 1
        faultType = 'outer';
        suggestedFile = 'IR014_1_175.mat';
    case 2
        faultType = 'inner';
        suggestedFile = 'IR021_1_214.mat';
    case 3
        faultType = 'ball';
        suggestedFile = 'B021_1_227.mat';
    otherwise
        error('Invalid case number. Choose 1, 2, or 3.');
end
fprintf('\n');
%% SECTION 2: LOAD REAL EXPERIMENTAL DATA FROM CWRU DATASET
%% ===================================================================
fprintf('=== Loading Real Experimental Data ===\n');
fprintf('Suggested file: %s\n', suggestedFile);
useDefault = input('Use suggested file? (1=Yes, 0=No to specify custom): ');
if useDefault == 1
    dataFile = suggestedFile;
else
    dataFile = input('Enter CWRU .mat filename: ', 's');
end
try
    fprintf('Loading %s...\n', dataFile);
    data = load(dataFile);
    
    varNames = fieldnames(data);
    fprintf('Variables in file: ');
    fprintf('%s ', varNames{:});
    fprintf('\n');
    
    deSignalName = '';
    for i = 1:length(varNames)
        if contains(varNames{i}, 'DE_time')
            deSignalName = varNames{i};
            break;
        end
    end
    
    if isempty(deSignalName)
        error('Could not find drive-end signal (looking for variable containing "DE_time")');
    end
    
    xBearing_exp = data.(deSignalName);
    
    if isfield(data, 'RPM')
        rpm_exp = data.RPM;
    else
        rpm_exp = 1797;
        fprintf('Warning: RPM not found in file, using default 1797 RPM\n');
    end
    
    fprintf('Successfully loaded signal: %s\n', deSignalName);
    fprintf('Signal length: %d samples\n', length(xBearing_exp));
    fprintf('Motor speed: %.0f RPM\n', rpm_exp);
    
catch ME
    error('Failed to load data file: %s\nError: %s', dataFile, ME.message);
end
%% SECTION 3: PROCESS EXPERIMENTAL DATA
%% ===================================================================
fprintf('\n=== Processing Experimental Data ===\n');
sf = 48000;  % Sampling frequency in Hz
dt = 1/sf;
t_exp = (0:length(xBearing_exp)-1)' * dt;
fShaft = rpm_exp / 60;  % Convert RPM to Hz
switch faultType
    case 'outer'
        FCC = 3.5848;  % BPFO for 9-ball bearing
    case 'inner'
        FCC = 5.4152;  % BPFI for 9-ball bearing
    case 'ball'
        FCC = 2*4.7135;  % BSF for 9-ball bearing
end
fFault = FCC * fShaft;
fprintf('Shaft frequency: %.2f Hz (%.0f RPM)\n', fShaft, rpm_exp);
fprintf('Fault frequency: %.2f Hz (FCC = %.4f)\n', fFault, FCC);
fprintf('Extracting 3 features from experimental signal (RMS, Kurtosis, Rmsf)...\n');
features_exp = extract_features_3only(xBearing_exp, sf);
weights = set_feature_weights_3only();
[mean_vals, std_vals] = compute_normalization_params(features_exp);
%% SECTION 4: DEFINE INITIAL SIMULATION PARAMETERS
%% ===================================================================
fprintf('\n=== Setting Up Simulation Parameters ===\n');
params = struct();
params.E = 2.07e11;
params.nu = 0.3;
params.k_hertz = 9.2e9;
params.gamma = 13.2e-6;
params.alpha = 0.11;
params.beta = 5.2e-6;
params.bounds = struct();
params.bounds.E = [1.8e11, 2.3e11];
params.bounds.nu = [0.25, 0.35];
params.bounds.k_hertz = [7e9, 13e9];
params.bounds.gamma = [8e-6, 20e-6];
params.bounds.alpha = [0.05, 0.25];
params.bounds.beta = [1e-6, 10e-6];
sim_duration = 10;  % seconds
t = 0:dt:(sim_duration-dt);
AImp = 0.5;
jitterFactor = 0;
SNR_db = 5;
fprintf('Simulation duration: %.1f seconds\n', sim_duration);
fprintf('Simulation samples: %d\n', length(t));
%% SECTION 5: GENERATE INITIAL (UNOPTIMIZED) SIMULATION
%% ===================================================================
fprintf('\n=== Generating Initial Simulation ===\n');
[xBearing_initial, features_initial] = generate_bearing_signal(...
    t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, params);
%% SECTION 6: PARAMETER OPTIMIZATION (DIGITAL TWIN CALIBRATION)
%% ===================================================================
fprintf('\n=== Starting Parameter Optimization (3 Features: RMS, Kurtosis, Rmsf) ===\n');
fprintf('Objective: Minimize difference between simulated and experimental features\n');
fprintf('*** OPTIMIZING ALL 6 PARAMETERS WITH NORMALIZATION ***\n\n');
run_optimization = input('Run optimization? (1 = Yes, 0 = No): ');

num_iterations = 10;

if run_optimization
    fprintf('\n');
    fprintf('╔════════════════════════════════════════════════════════════════╗\n');
    fprintf('║  ITERATIVE PARAMETER OPTIMIZATION (Multiple Refinement Loops)  ║\n');
    fprintf('╚════════════════════════════════════════════════════════════════╝\n');
    fprintf('\nThis may take several minutes depending on convergence.\n');
    fprintf('Running %d optimization iterations with parameter refinement...\n\n', num_iterations);
    
    % Initialize storage for history tracking
    num_iterations = 10;  % Number of optimization iterations
    optimization_history = struct();
    optimization_history.iteration = zeros(num_iterations, 1);
    optimization_history.exitflag = zeros(num_iterations, 1);
    optimization_history.resnorm = zeros(num_iterations, 1);
    optimization_history.E = zeros(num_iterations, 1);
    optimization_history.nu = zeros(num_iterations, 1);
    optimization_history.k_hertz = zeros(num_iterations, 1);
    optimization_history.gamma = zeros(num_iterations, 1);
    optimization_history.alpha = zeros(num_iterations, 1);
    optimization_history.beta = zeros(num_iterations, 1);
    optimization_history.RMS_error = zeros(num_iterations, 1);
    optimization_history.Ku_error = zeros(num_iterations, 1);
    optimization_history.Rmsf_error = zeros(num_iterations, 1);
    optimization_history.total_error = zeros(num_iterations, 1);
    optimization_history.time = zeros(num_iterations, 1);
    
    % Reference values for normalization
    E_ref = params.E;
    nu_ref = params.nu;
    k_hertz_ref = params.k_hertz;
    gamma_ref = params.gamma;
    alpha_ref = params.alpha;
    beta_ref = params.beta;
    
    fprintf('═══════════════════════════════════════════════════════════════\n');
    fprintf('NORMALIZATION REFERENCE VALUES\n');
    fprintf('═══════════════════════════════════════════════════════════════\n');
    fprintf('E_ref       = %.4e Pa\n', E_ref);
    fprintf('nu_ref      = %.4f\n', nu_ref);
    fprintf('k_hertz_ref = %.4e N/m^(3/2)\n', k_hertz_ref);
    fprintf('gamma_ref   = %.4e m\n', gamma_ref);
    fprintf('alpha_ref   = %.4f\n', alpha_ref);
    fprintf('beta_ref    = %.4e\n', beta_ref);
    fprintf('\n');
    
    % Setup optimization options (same for all iterations)
    options = optimoptions('lsqnonlin', ...
        'Display', 'iter', ...
        'MaxIterations', 100, ...
        'FunctionTolerance', 1e-12, ...
        'StepTolerance', 1e-12, ...
        'OptimalityTolerance', 1e-12, ...
        'FinDiffType', 'central', ...
        'FinDiffRelStep', 1e-6, ...
        'ScaleProblem', 'jacobian');
    
    % ====================================================================
    % ITERATIVE OPTIMIZATION LOOP
    % ====================================================================
    
    for iter = 1:num_iterations
        fprintf('\n');
        fprintf('╔════════════════════════════════════════════════════════════════╗\n');
        fprintf('║  ITERATION %d / %d                                              ║\n', iter, num_iterations);
        fprintf('╚════════════════════════════════════════════════════════════════╝\n');
        
        % Store iteration number
        optimization_history.iteration(iter) = iter;
        
        % Current parameters (from previous iteration or initial guess)
        p0_physical = [params.E; params.nu; params.k_hertz; params.gamma; params.alpha; params.beta];
        
        fprintf('\n--- Current Parameter Values (Iteration %d) ---\n', iter);
        fprintf('E         = %.4e Pa\n', p0_physical(1));
        fprintf('nu        = %.4f\n', p0_physical(2));
        fprintf('k_hertz   = %.4e N/m^(3/2)\n', p0_physical(3));
        fprintf('gamma     = %.4e m\n', p0_physical(4));
        fprintf('alpha     = %.4f\n', p0_physical(5));
        fprintf('beta      = %.4e\n', p0_physical(6));
        
        % Normalize initial parameters
        p0_normalized = [
            params.E / E_ref;
            params.nu / nu_ref;
            params.k_hertz / k_hertz_ref;
            params.gamma / gamma_ref;
            params.alpha / alpha_ref;
            params.beta / beta_ref
        ];
        
        % Set bounds (normalized)
        lb_normalized = [
            params.bounds.E(1) / E_ref;
            params.bounds.nu(1) / nu_ref;
            params.bounds.k_hertz(1) / k_hertz_ref;
            params.bounds.gamma(1) / gamma_ref;
            params.bounds.alpha(1) / alpha_ref;
            params.bounds.beta(1) / beta_ref
        ];
        
        ub_normalized = [
            params.bounds.E(2) / E_ref;
            params.bounds.nu(2) / nu_ref;
            params.bounds.k_hertz(2) / k_hertz_ref;
            params.bounds.gamma(2) / gamma_ref;
            params.bounds.alpha(2) / alpha_ref;
            params.bounds.beta(2) / beta_ref
        ];
        
        % Define objective function for this iteration
        objective_func = @(p_norm) compute_feature_error_normalized(p_norm, ...
            E_ref, nu_ref, k_hertz_ref, gamma_ref, alpha_ref, beta_ref, ...
            t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, ...
            features_exp, mean_vals, std_vals, weights);
        
        % Run optimization
        fprintf('\n--- Running lsqnonlin Optimization ---\n');
        tic;
        [p_opt_normalized, resnorm, residual, exitflag, output] = lsqnonlin(...
            objective_func, p0_normalized, lb_normalized, ub_normalized, options);
        iter_time = toc;
        
        % De-normalize optimized parameters
        p_opt = [
            p_opt_normalized(1) * E_ref;
            p_opt_normalized(2) * nu_ref;
            p_opt_normalized(3) * k_hertz_ref;
            p_opt_normalized(4) * gamma_ref;
            p_opt_normalized(5) * alpha_ref;
            p_opt_normalized(6) * beta_ref
        ];
        
        % Update params for next iteration
        params.E = p_opt(1);
        params.nu = p_opt(2);
        params.k_hertz = p_opt(3);
        params.gamma = p_opt(4);
        params.alpha = p_opt(5);
        params.beta = p_opt(6);
        
        % Store optimization results
        optimization_history.exitflag(iter) = exitflag;
        optimization_history.resnorm(iter) = resnorm;
        optimization_history.E(iter) = p_opt(1);
        optimization_history.nu(iter) = p_opt(2);
        optimization_history.k_hertz(iter) = p_opt(3);
        optimization_history.gamma(iter) = p_opt(4);
        optimization_history.alpha(iter) = p_opt(5);
        optimization_history.beta(iter) = p_opt(6);
        optimization_history.time(iter) = iter_time;
        
        % Generate optimized signal with new parameters
        [xBearing_iter, features_iter] = generate_bearing_signal(...
            t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, params);
        
        % Calculate feature errors
        error_RMS = abs(features_iter.RMS - features_exp.RMS) / features_exp.RMS * 100;
        error_Ku = abs(features_iter.Ku - features_exp.Ku) / features_exp.Ku * 100;
        error_Rmsf = abs(features_iter.Rmsf - features_exp.Rmsf) / features_exp.Rmsf * 100;
        total_error = error_RMS + error_Ku + error_Rmsf;
        
        % Store feature errors
        optimization_history.RMS_error(iter) = error_RMS;
        optimization_history.Ku_error(iter) = error_Ku;
        optimization_history.Rmsf_error(iter) = error_Rmsf;
        optimization_history.total_error(iter) = total_error;
        
        % Print iteration results
        fprintf('\n╔═══════════════════════════════════════════════════════════════╗\n');
        fprintf('║  ITERATION %d RESULTS                                           ║\n', iter);
        fprintf('╚═══════════════════════════════════════════════════════════════╝\n');
        fprintf('Exit flag:           %d (1-4 = success, 0 = failed)\n', exitflag);
        fprintf('Residual norm:       %.6e\n', resnorm);
        fprintf('Optimization time:   %.3f seconds\n', iter_time);
        fprintf('Iterations:          %d\n', output.iterations);
        fprintf('\n');
        
        fprintf('PARAMETER VALUES (Iteration %d)\n', iter);
        fprintf('─────────────────────────────────────────────────────\n');
        fprintf('E         = %.4e Pa\n', p_opt(1));
        fprintf('nu        = %.4f\n', p_opt(2));
        fprintf('k_hertz   = %.4e N/m^(3/2)\n', p_opt(3));
        fprintf('gamma     = %.4e m\n', p_opt(4));
        fprintf('alpha     = %.4f\n', p_opt(5));
        fprintf('beta      = %.4e\n', p_opt(6));
        fprintf('\n');
        
        fprintf('FEATURE ERRORS (Iteration %d)\n', iter);
        fprintf('─────────────────────────────────────────────────────\n');
        fprintf('%-20s %12.4f %% (Exp: %.6f, Sim: %.6f)\n', 'RMS Error', ...
            error_RMS, features_exp.RMS, features_iter.RMS);
        fprintf('%-20s %12.4f %% (Exp: %.6f, Sim: %.6f)\n', 'Kurtosis Error', ...
            error_Ku, features_exp.Ku, features_iter.Ku);
        fprintf('%-20s %12.4f %% (Exp: %.6f, Sim: %.6f)\n', 'Rmsf Error', ...
            error_Rmsf, features_exp.Rmsf, features_iter.Rmsf);
        fprintf('%-20s %12.4f %%\n', 'Total Error', total_error);
        fprintf('\n');
        
        % Check convergence
        if iter > 1
            error_reduction = optimization_history.total_error(iter-1) - optimization_history.total_error(iter);
            percent_reduction = error_reduction / optimization_history.total_error(iter-1) * 100;
            fprintf('Error Reduction from Iteration %d: %.4f %% (%.2f%% change)\n', ...
                iter-1, error_reduction, percent_reduction);
            
            % Convergence criterion: if error reduction < 0.5%, warn user
            if abs(percent_reduction) < 0.5
                fprintf('⚠️  WARNING: Error reduction < 0.5%% - may have converged\n');
            end
        end
        fprintf('\n');
        
    end % End of iteration loop
    
    % SUMMARY OF ALL ITERATIONS
    fprintf('\n\n');
    fprintf('║  OPTIMIZATION SUMMARY (All %d Iterations)                      ║\n', num_iterations);
    
    % Create summary table
    fprintf('ITERATION HISTORY - TOTAL ERRORS\n');
    fprintf('─────────────────────────────────────────────────────────────────\n');
    fprintf('%5s %10s %12s %12s %12s %12s\n', 'Iter', 'Residual', 'RMS Err(%)', 'Ku Err(%)', 'Rmsf Err(%)', 'Total Err(%)');
    fprintf('%5s %10s %12s %12s %12s %12s\n', '────', '─────────', '──────────', '──────────', '──────────', '──────────');
    
    for iter = 1:num_iterations
        fprintf('%5d %10.4e %12.4f %12.4f %12.4f %12.4f\n', iter, ...
            optimization_history.resnorm(iter), ...
            optimization_history.RMS_error(iter), ...
            optimization_history.Ku_error(iter), ...
            optimization_history.Rmsf_error(iter), ...
            optimization_history.total_error(iter));
    end
    
    % Final parameter values
    fprintf('\n\nFINAL OPTIMIZED PARAMETERS (After %d Iterations)\n', num_iterations);
    fprintf('─────────────────────────────────────────────────────\n');
    fprintf('E         = %.4e Pa\n', optimization_history.E(end));
    fprintf('nu        = %.4f\n', optimization_history.nu(end));
    fprintf('k_hertz   = %.4e N/m^(3/2)\n', optimization_history.k_hertz(end));
    fprintf('gamma     = %.4e m\n', optimization_history.gamma(end));
    fprintf('alpha     = %.4f\n', optimization_history.alpha(end));
    fprintf('beta      = %.4e\n', optimization_history.beta(end));
    
    % Error reduction statistics
    fprintf('\n\nOPTIMIZATION STATISTICS\n');
    fprintf('─────────────────────────────────────────────────────\n');
    fprintf('Total Error Reduction:     %.4f %% (Iter 1 to Iter %d)\n', ...
        optimization_history.total_error(1) - optimization_history.total_error(end), num_iterations);
    fprintf('Total Optimization Time:   %.2f seconds\n', sum(optimization_history.time));
    fprintf('Average Time per Iteration: %.2f seconds\n', mean(optimization_history.time));
    fprintf('Best Exit Flag:            %d (Iteration %d)\n', ...
        max(optimization_history.exitflag), find(optimization_history.exitflag == max(optimization_history.exitflag), 1));
    
    % Generate final optimized signal
    fprintf('\n\nGenerating final optimized signal...\n');
    [xBearing_optimized, features_optimized] = generate_bearing_signal(...
        t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, params);
    
    fprintf('Done!\n\n');
    
else
    fprintf('\nSkipping optimization. Using initial parameters.\n');
    xBearing_optimized = xBearing_initial;
    optimization_history = [];
end
%% PLOTS
figure('Name', 'Simulated vs Experimental Signals', 'Position', [200 200 1400 800]);

% --- ROW 1: TIME DOMAIN (3 signals) ---

% Column 1: Initial Generated Signal
subplot(2,3,1);
plot(t, xBearing_initial, 'b', 'LineWidth', 1.1);
xlim([0, min(0.25, t(end))]);
xlabel('Time (s)');
ylabel('Amplitude');
title('Initial Generated Signal - Time Domain');
grid on;

% Column 2: Optimized Generated Signal
subplot(2,3,2);
plot(t, xBearing_optimized, 'g', 'LineWidth', 1.1);
xlim([0, min(0.25, t(end))]);
xlabel('Time (s)');
ylabel('Amplitude');
title('Optimized Signal - Time Domain');
grid on;

% Column 3: Experimental Signal
subplot(2,3,3);
plot(t_exp, xBearing_exp, 'r', 'LineWidth', 1.1);
xlim([0, min(0.25, t_exp(end))]);
xlabel('Time (s)');
ylabel('Amplitude');
title('Experimental Signal - Time Domain');
grid on;

% --- ROW 2: ENVELOPE SPECTRUM (3 signals) ---

% Compute envelopes and FFTs
Ngen = length(xBearing_initial);
env_gen = abs(hilbert(xBearing_initial));
env_gen_fft = abs(fft(env_gen));
f_gen = (0:Ngen-1) * sf/Ngen;

Nopt = length(xBearing_optimized);
env_opt = abs(hilbert(xBearing_optimized));
env_opt_fft = abs(fft(env_opt));
f_opt = (0:Nopt-1) * sf/Nopt;

Nexp = length(xBearing_exp);
env_exp = abs(hilbert(xBearing_exp));
env_exp_fft = abs(fft(env_exp));
f_exp = (0:Nexp-1) * sf/Nexp;

% Column 1: Initial Generated Envelope Spectrum
subplot(2,3,4);
plot(f_gen(1:round(Ngen/2)), env_gen_fft(1:round(Ngen/2)), 'b', 'LineWidth', 1.1);
xlabel('Frequency (Hz)');
ylabel('Envelope Magnitude');
title('Initial Generated: Envelope Spectrum');
grid on;
xlim([0, min(1000, sf/2)]);

% Column 2: Optimized Generated Envelope Spectrum
subplot(2,3,5);
plot(f_opt(1:round(Nopt/2)), env_opt_fft(1:round(Nopt/2)), 'g', 'LineWidth', 1.1);
xlabel('Frequency (Hz)');
ylabel('Envelope Magnitude');
title('Optimized: Envelope Spectrum');
grid on;
xlim([0, min(1000, sf/2)]);

% Column 3: Experimental Envelope Spectrum
subplot(2,3,6);
plot(f_exp(1:round(Nexp/2)), env_exp_fft(1:round(Nexp/2)), 'r', 'LineWidth', 1.1);
xlabel('Frequency (Hz)');
ylabel('Envelope Magnitude');
title('Experimental: Envelope Spectrum');
grid on;
xlim([0, min(1000, sf/2)]);

sgtitle('Vibration Signal Comparison: Initial vs Optimized vs Experimental');

%% =========================================================================
%% FUNCTION LIBRARY (3 FEATURES ONLY)

%% FUNCTION 1: Generate Bearing Signal
function [xBearing, features] = generate_bearing_signal(t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, params)
    persistent healthy_noise_data
    
    if isempty(healthy_noise_data)
        fprintf('  Loading healthy bearing noise (one-time)...\n');
        try
            healthy_file = 'Time_Normal_1_098.mat';
            data_healthy = load(healthy_file);
            varNames = fieldnames(data_healthy);
            
            for i = 1:length(varNames)
                if contains(varNames{i}, 'DE_time')
                    healthy_noise_data = data_healthy.(varNames{i});
                    break;
                end
            end
            
            if isempty(healthy_noise_data)
                warning('Healthy data not found, falling back to Gaussian noise');
                healthy_noise_data = [];
            else
                healthy_noise_data = healthy_noise_data(:);
                fprintf('  Healthy noise loaded: %d samples\n', length(healthy_noise_data));
            end
        catch
            warning('Failed to load healthy bearing data, using Gaussian noise');
            healthy_noise_data = [];
        end
    end
    
    fn_base = 3500;
    zita_base = 0.05;
    
    fn = fn_base * sqrt(params.E / 2.07e11);
    zita = zita_base * (params.alpha / 0.11);
    
    Lsdof = 2^8;
    tImp = (0:Lsdof-1)/sf;
    omegan = fn*(2*pi);
    omegad = omegan*sqrt(1-zita^2);
    
    AImp_scaled = AImp * nthroot((params.k_hertz / 9.2e9)^2,5) * nthroot((params.gamma / 13.2e-6)^3,5);
    
    xImp_unit = exp(-zita*omegan*tImp).*sin(omegad*tImp);
    
    num = round(t(end)*fFault);
    numberOfImpulses = num(end);
    
    deltaTimeImp = 1/fFault;
    meanDeltaTimeImp = mean(deltaTimeImp);
    jitterFactor_scaled = jitterFactor*0.005;
    varDeltaTimeImp = (jitterFactor_scaled*meanDeltaTimeImp)^2;
    deltaTimeImp = sqrt(varDeltaTimeImp)*randn([1 numberOfImpulses-1]) + meanDeltaTimeImp;
    deltaTimpIndex = round(deltaTimeImp*sf);
    indexImpulses = [1 cumsum(deltaTimpIndex)];
    index = length(indexImpulses);
    while indexImpulses(index)/sf > t(end)
        index = index - 1;
    end
    indexImpulses = indexImpulses(1:index);
    
    amplitude_variability = 0;
    num_impulses = length(indexImpulses);
    random_amplitudes = 1 + amplitude_variability * randn(1, num_impulses);
    random_amplitudes(random_amplitudes < 0.5) = 0.5;
    random_amplitudes(random_amplitudes > 1.5) = 1.5;
    
    ImpVec = zeros(1,length(t));
    for i = 1:num_impulses
        ImpVec(indexImpulses(i)) = AImp_scaled * random_amplitudes(i);
    end
    
    xConv_raw = conv(ImpVec,xImp_unit,'same');
    
    N_t = length(t);
    xConv_raw = xConv_raw(:);
    if length(xConv_raw) > N_t
        xConv_raw = xConv_raw(1:N_t);
    elseif length(xConv_raw) < N_t
        xConv_raw = [xConv_raw; zeros(N_t - length(xConv_raw), 1)];
    end
    
    if strcmp(faultType, 'inner')
        q_m = 0.3;
        modulation = 1 + q_m * cos(2*pi*fShaft*(0:N_t-1)'/sf);
        xConv = modulation .* xConv_raw;
    elseif strcmp(faultType, 'outer')
        xConv = xConv_raw;
    elseif strcmp(faultType, 'ball')
        q_m = 0.5;
        modulation = 1 + q_m * cos(2*pi*fShaft*(0:N_t-1)'/sf);
        xConv = modulation .* xConv_raw;
    else
        xConv = xConv_raw;
    end
    
    t = t(:);
    xShaft = 0.05*sin(2*pi*fShaft.*t) + 0.05*sin(2*pi*2*fShaft.*t);
    
    if params.beta > 0
        [b_filt, a_filt] = butter(4, 0.8, 'low');
        damping_factor = 1 - (params.beta / 5.2e-6) * 0.1;
        xConv = damping_factor * filtfilt(b_filt, a_filt, xConv);
    end
    
    if ~isempty(healthy_noise_data)
        N_healthy = length(healthy_noise_data);
        
        if N_healthy < N_t
            num_repeats = ceil(N_t / N_healthy);
            noise_extended = repmat(healthy_noise_data, num_repeats, 1);
            noise = noise_extended(1:N_t);
        else
            noise = healthy_noise_data(1:N_t);
        end
        
        %signal_power = rms(xConv)^2;
        %noise_power_current = rms(noise)^2;
        %SNR_linear = 10^(SNR_db/10);
        %noise_scale = sqrt(signal_power / (SNR_linear * noise_power_current));
        %noise = noise * noise_scale;
        
    else
        noise = awgn(xConv, SNR_db, 'measured') - xConv;
    end
    
    xBearing = xShaft + xConv + noise;
    
    features = extract_features_3only(xBearing, sf);
end

%% FUNCTION 2: Extract ONLY 3 Features (RMS, Ku, Rmsf)
function features = extract_features_3only(xBearing, sf)
    xBearing = xBearing(:);
    N = length(xBearing);
    
    % Feature 1: RMS
    features.RMS = sqrt(mean(xBearing.^2));
    
    % Feature 2: Kurtosis
    features.Ku = kurtosis(xBearing);
    
    % Feature 3: Rmsf (RMS Frequency)
    X = abs(fft(xBearing));
    X = X(1:N/2+1); 
    X = X * 2/N;    
    X(1) = X(1)/2; 
    f = (0:N/2)' * sf/N;
    X_no_dc = X(2:end);
    f_no_dc = f(2:end);
    X_norm = X_no_dc / (sum(X_no_dc) + eps);
    features.Rmsf = sqrt(sum((f_no_dc.^2) .* X_norm));
end

%% FUNCTION 3: Normalize Features with Weights (3 Features Only)
function features_norm_weighted = normalize_features_weighted(features, mean_vals, std_vals, weights)
    features_norm_weighted = struct();
    
    % RMS
    if std_vals.RMS < 1e-10
        features_norm_weighted.RMS = features.RMS - mean_vals.RMS;
    else
        features_norm_weighted.RMS = (features.RMS - mean_vals.RMS) / std_vals.RMS;
    end
    features_norm_weighted.RMS = weights.RMS * features_norm_weighted.RMS;
    
    % Ku
    if std_vals.Ku < 1e-10
        features_norm_weighted.Ku = features.Ku - mean_vals.Ku;
    else
        features_norm_weighted.Ku = (features.Ku - mean_vals.Ku) / std_vals.Ku;
    end
    features_norm_weighted.Ku = weights.Ku * features_norm_weighted.Ku;
    
    % Rmsf
    if std_vals.Rmsf < 1e-10
        features_norm_weighted.Rmsf = features.Rmsf - mean_vals.Rmsf;
    else
        features_norm_weighted.Rmsf = (features.Rmsf - mean_vals.Rmsf) / std_vals.Rmsf;
    end
    features_norm_weighted.Rmsf = weights.Rmsf * features_norm_weighted.Rmsf;
end

%% FUNCTION 4: Set Feature Weights (3 Features Only)
function weights = set_feature_weights_3only()
    weights = struct();
    weights.RMS = 1.0;
    weights.Ku = 1.0;
    weights.Rmsf = 1.0;
end

%% FUNCTION 5: Compute Normalization Parameters (3 Features Only)
function [mean_vals, std_vals] = compute_normalization_params(features_exp)
    mean_vals = struct();
    std_vals = struct();
    
    mean_vals.RMS = features_exp.RMS;
    std_vals.RMS = max(abs(features_exp.RMS) * 0.1, 1e-10);
    
    mean_vals.Ku = features_exp.Ku;
    std_vals.Ku = max(abs(features_exp.Ku) * 0.1, 1e-10);
    
    mean_vals.Rmsf = features_exp.Rmsf;
    std_vals.Rmsf = max(abs(features_exp.Rmsf) * 0.1, 1e-10);
end

%% FUNCTION 6: Wrapper for Normalized Optimization
function error = compute_feature_error_normalized(p_norm, ...
    E_ref, nu_ref, k_hertz_ref, gamma_ref, alpha_ref, beta_ref, ...
    t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, ...
    features_exp, mean_vals, std_vals, weights)
    
    E_physical = p_norm(1) * E_ref;
    nu_physical = p_norm(2) * nu_ref;
    k_hertz_physical = p_norm(3) * k_hertz_ref;
    gamma_physical = p_norm(4) * gamma_ref;
    alpha_physical = p_norm(5) * alpha_ref;
    beta_physical = p_norm(6) * beta_ref;
    
    p_physical = [E_physical; nu_physical; k_hertz_physical; gamma_physical; alpha_physical; beta_physical];
    
    error = compute_feature_error(p_physical, t, sf, faultType, fShaft, fFault, ...
        AImp, SNR_db, jitterFactor, features_exp, mean_vals, std_vals, weights);
end

%% FUNCTION 7: Main Error Function (3 Features Only)
function error = compute_feature_error(p, t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, features_exp, mean_vals, std_vals, weights)
    
    params_temp = struct();
    params_temp.E = p(1);
    params_temp.nu = p(2);
    params_temp.k_hertz = p(3);
    params_temp.gamma = p(4);
    params_temp.alpha = p(5);
    params_temp.beta = p(6);
    
    try
        [~, features_sim] = generate_bearing_signal(t, sf, faultType, fShaft, fFault, AImp, SNR_db, jitterFactor, params_temp);
        
        features_sim_weighted = normalize_features_weighted(features_sim, mean_vals, std_vals, weights);
        features_exp_weighted = normalize_features_weighted(features_exp, mean_vals, std_vals, weights);
        
        % Compute error for ONLY 3 features
        error = zeros(3, 1);
        error(1) = features_sim_weighted.RMS - features_exp_weighted.RMS;
        error(2) = features_sim_weighted.Ku - features_exp_weighted.Ku;
        error(3) = features_sim_weighted.Rmsf - features_exp_weighted.Rmsf;
        
        if any(isnan(error)) || any(isinf(error))
            fprintf('  WARNING: NaN/Inf detected in error vector\n');
            error = 1e6 * ones(3, 1);
        end
        
    catch ME
        fprintf('  ERROR in simulation: %s\n', ME.message);
        error = 1e6 * ones(3, 1);
    end
end
