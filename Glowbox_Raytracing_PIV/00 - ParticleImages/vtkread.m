function StructOut = vtkread(varargin)
    % VTKREAD Reads VTK into a 3D Matlab array.
    % Only implementation performed was for rectilinear grid data types.
    % Output is a struct containing the fields found by reading the file.
    %  Fernando Zigunov, 2023 
    % Syntax: StructOut = vtkread(filename)
    % Syntax: StructOut = vtkread(filename, verbose)

    if length(varargin)==1
        filename=varargin{1};
        verbose=false;
    elseif length(varargin)==2
        filename=varargin{1};
        verbose=varargin{2};
    else
        error('Only 1 or 2 parameters accepted as input.')
    end

    if ~exist(filename, 'file')
        error('This file does not exist.');
    end

    readCharCount = 5e6;
    
    fid = fopen(filename, 'r','b'); %Reads big-endian files
    readData = 0;
    nextField = '';
    nextFieldType = 'float';
    isNextFieldScalar = 0;
    nextFieldLength = 0;    

    StructOut = struct;

    while (~feof(fid))
        if readData
            %Presizes result
            if strcmpi(dataType, 'scalar')
                StructOut.(nextField) = zeros(StructOut.DIMENSIONS);
            elseif strcmpi(dataType, 'coords')
                StructOut.(nextField) = zeros(nextFieldLength,1);
            elseif strcmpi(dataType, 'field')
                StructOut.(nextField) = zeros(nextFieldLength);
            end
            %Ready to read the data in the next line
            charsRead = 0;
            while(charsRead < prod(nextFieldLength))
                %Reads next set of characters. Checks if this is the last set
                remChars = prod(nextFieldLength) - charsRead;
                readNextChars = min(remChars, readCharCount);
                S = fread(fid, readNextChars, nextFieldType);
                StructOut.(nextField)((charsRead+1):(charsRead+readNextChars)) = S;
                charsRead = charsRead + readNextChars;
                
                if verbose
                    disp(['Reading Field ' nextField ':' num2str(charsRead) '/' num2str(nextFieldLength) '(' num2str(100*charsRead/nextFieldLength,3) '%)' '...']);
                end
            end
            readData = 0;
        else
            %Still reading human-readable strings
            S = fgetl(fid);
            try
                S = split(S, ' ');
            catch
                S = {''}; %For some reason the end of file character looks like a number and kills the "split" function
            end
            if contains(upper(S{1}),'X_COORDINATES')
                nextField = 'X_COORDINATES';
                nextFieldType = lower(S{3});
                nextFieldLength = str2double(S{2});
                readData = 1;
                dataType = 'COORDS';
            elseif contains(upper(S{1}),'Y_COORDINATES')
                nextField = 'Y_COORDINATES';
                nextFieldType = lower(S{3});
                nextFieldLength = str2double(S{2});
                readData = 1;
                dataType = 'COORDS';
            elseif contains(upper(S{1}),'Z_COORDINATES')
                nextField = 'Z_COORDINATES';
                nextFieldType = lower(S{3});
                nextFieldLength = str2double(S{2});
                readData = 1;
                dataType = 'COORDS';
            elseif contains(upper(S{1}),'DIMENSIONS')
                StructOut.DIMENSIONS = [str2double(S{2}) str2double(S{3}) str2double(S{4})];
                readData = 0;
            elseif contains(upper(S{1}),'POINT_DATA')
                StructOut.N_POINTS = str2double(S{2});
                nextFieldLength = str2double(S{2});
                readData = 0;
            elseif contains(upper(S{1}),'SCALARS')
                nextField = S{2};
                nextFieldType = lower(S{3});
                readData = 0;
                dataType = 'SCALAR';
            elseif contains(upper(S{1}),'LOOKUP')
                readData = 1;
            elseif contains(upper(S{1}),'DATASET')
                if strcmpi(S{2},'RECTILINEAR_GRID')
                    dataType = S{2};
                elseif strcmpi(S{2},'FIELD')
                    dataType = S{2};
                    %If it's a field, then gets field name
                    S = fgetl(fid);
                    S = fgetl(fid);
                    try
                        S = split(S, ' ');
                        nextField = S{1};
                        nextFieldLength = [str2double(S{2}) str2double(S{3})];  
                        readData = 1;                      
                    catch
                        error('Line after field must include field name and size i.e. FIELD_NAME X Y float')
                    end
                else
                    error('This data set does not contain a supported type. Implemented: RECTILINEAR_GRID, FIELD.');
                end
            end 

        end
    end

    fclose(fid);

end
